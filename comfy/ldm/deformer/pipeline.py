import torch


from ... import model_management, utils
from ..audio_separation import RATE, WindowedSeparator
from .model import SOURCES, VARIANTS, DeFormer

SEGMENT = 4 * RATE


class DeFormerSeparator(WindowedSeparator):
    def __init__(self, model, target, device, bf16):
        self.stems = SOURCES if target == "all" else (target,)
        self.indices = [SOURCES.index(name) for name in self.stems]
        self.bf16 = bf16
        super().__init__(model, device)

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
        return cls(model, target, device, bf16)

    def predict(self, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            return self.patcher.model(batch, self.indices)

    def separate(self, waveform, sample_rate):
        tracks = self.render(waveform, sample_rate, SEGMENT, len(self.indices))
        return dict(zip(self.stems, tracks))
