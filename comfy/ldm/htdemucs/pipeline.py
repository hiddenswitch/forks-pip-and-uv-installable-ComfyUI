import torch

from ... import model_management, utils
from ..audio_separation import WindowedSeparator
from .model import HTDemucs

SEGMENT = 343980
STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")


class DemucsSeparator:
    def __init__(self, models, stems, target):
        if target != "all" and target not in stems:
            raise ValueError(f"Expected one of {stems} or all")
        self.models = models
        self.stems = stems if target == "all" else (target,)
        self.indices = [stems.index(name) for name in self.stems]
        self.count = len(stems)

    @classmethod
    def load(cls, path, target):
        weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        variant = (metadata or {}).get("htdemucs")
        if variant not in ("htdemucs", "htdemucs_ft", "htdemucs_6s"):
            raise ValueError("Expected a converted HTDemucs checkpoint")
        stems = STEMS if variant == "htdemucs_6s" else STEMS[:4]
        models = []
        for index in range(4 if variant == "htdemucs_ft" else 1):
            prefix = f"{index}."
            state = {k[len(prefix) :]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}
            with torch.device("meta"):
                model = HTDemucs(len(stems))
            model.load_state_dict(state, strict=True, assign=True)
            models.append(WindowedSeparator(model, model_management.get_torch_device()))
        if weights:
            raise ValueError("Unexpected extra HTDemucs tensors")
        return cls(models, stems, target)

    @torch.inference_mode()
    def separate(self, waveform, sample_rate):
        if len(self.models) == 1:
            tracks = self.models[0].render(waveform, sample_rate, SEGMENT, self.count)
            return {name: tracks[i] for name, i in zip(self.stems, self.indices)}
        # Each fine-tune predicts all four stems. Only its designated output contributes.
        outputs = {}
        for name, i in zip(self.stems, self.indices):
            tracks = self.models[i].render(waveform, sample_rate, SEGMENT, self.count)
            outputs[name] = tracks[i].clone()
        return outputs
