import torch
import torch.nn.functional as F

from .. import audio, model_management, utils
from ..model_patcher import get_model_patcher_class

RATE = 44100


class WindowedSeparator:
    def __init__(self, model, device):
        model.eval().requires_grad_(False)
        self.patcher = get_model_patcher_class()(
            model,
            load_device=device,
            offload_device=model_management.unet_offload_device(),
        )
        model_management.archive_model_dtypes(model)

    def predict(self, batch):
        return self.patcher.model(batch)

    @torch.inference_mode()
    def render(self, waveform, sample_rate, segment, count, overlap=2):
        if waveform.ndim != 2 or waveform.size(0) not in (1, 2) or not waveform.size(-1):
            raise ValueError("Separation requires nonempty mono or stereo audio")
        model_management.load_models_gpu([self.patcher])
        device = self.patcher.load_device
        mix = audio.resample(waveform.float().cpu().expand(2, -1), sample_rate, RATE)
        length = mix.size(-1)
        last = max(0, length - segment)
        starts = [*range(0, last, segment // overlap), last]
        mix = F.pad(mix, (0, max(0, segment - length)))
        window = torch.hann_window(segment).clamp_min_(0.01)
        tracks = torch.zeros(count, *mix.shape)
        total = torch.zeros(mix.size(-1))
        progress = utils.ProgressBar(len(starts))
        for start in starts:
            model_management.throw_exception_if_processing_interrupted()
            span = slice(start, start + segment)
            result = self.predict(mix[None, :, span].to(device))
            tracks[..., span] += result[0].float().cpu() * window
            total[span] += window
            progress.update(1)
        tracks.div_(total)
        outputs = audio.resample(tracks[..., :length], RATE, sample_rate)
        return outputs[..., : waveform.size(-1)].contiguous()
