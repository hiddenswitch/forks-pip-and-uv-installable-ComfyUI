import torch
import torch.nn.functional as F

from ... import audio, model_management, utils
from ...model_patcher import get_model_patcher_class
from .model import SOURCES, VARIANTS, DeFormer

RATE = 44100
SEGMENT = 4 * RATE


class DeFormerSeparator:
    def __init__(self, model, target, device, bf16):
        self.stems = SOURCES if target == "all" else (target,)
        self.indices = [SOURCES.index(name) for name in self.stems]
        self.bf16 = bf16
        self.patcher = get_model_patcher_class()(
            model, load_device=device, offload_device=model_management.unet_offload_device()
        )
        model_management.archive_model_dtypes(model)

    @classmethod
    def load(cls, path, target, precision):
        weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        variant = (metadata or {}).get("deformer")
        if variant not in VARIANTS:
            raise ValueError("Expected a converted DeFormer checkpoint")
        with torch.device("meta"):
            model = DeFormer(*VARIANTS[variant], low_memory=precision == "low_memory")
        model.load_state_dict(weights, strict=True, assign=True)
        device = model_management.get_torch_device()
        bf16 = precision != "float32" and device.type == "cuda" and model_management.should_use_bf16(device)
        return cls(model.eval().requires_grad_(False), target, device, bf16)

    @torch.inference_mode()
    def separate(self, waveform, sample_rate):
        if waveform.ndim != 2 or waveform.size(0) not in (1, 2) or not waveform.size(-1):
            raise ValueError("DeFormer requires nonempty mono or stereo audio")
        model_management.load_models_gpu([self.patcher])
        device = self.patcher.load_device
        mix = audio.resample(waveform.float().cpu().expand(2, -1), sample_rate, RATE)
        length = mix.size(-1)
        last = max(0, length - SEGMENT)
        starts = [*range(0, last, SEGMENT // 2), last]
        mix = F.pad(mix, (0, max(0, SEGMENT - length)))
        window = torch.hann_window(SEGMENT).clamp_min_(0.01)
        tracks = torch.zeros(len(self.indices), *mix.shape)
        total = torch.zeros(mix.size(-1))
        progress = utils.ProgressBar(len(starts))
        for start in starts:
            model_management.throw_exception_if_processing_interrupted()
            span = slice(start, start + SEGMENT)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                result = self.patcher.model(mix[None, :, span].to(device), self.indices)
            tracks[..., span] += result[0].float().cpu() * window
            total[span] += window
            progress.update(1)
        tracks.div_(total)
        outputs = audio.resample(tracks[..., :length], RATE, sample_rate)
        return dict(zip(self.stems, outputs[..., : waveform.size(-1)].contiguous()))
