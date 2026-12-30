from pathlib import Path

import torch

from ... import model_management, utils
from ..audio_separation import WindowedSeparator
from .model import RATE, RoFormer

# Architecture, segment seconds, output names, residual name for single-output models
PRESETS = {
    "roformer_bs_317": (False, 8, ("vocals",), "instrumental"),
    "roformer_mel_kj": (True, 8, ("vocals",), "instrumental"),
    "roformer_instrumental": (True, 8, ("instrumental",), "vocals"),
    "roformer_duality_v2": (True, 11, ("vocals", "instrumental"), None),
    "roformer_karaoke": (True, 11, ("lead_vocals", "backing"), None),
    "roformer_dereverb": (True, 8, ("dry",), "reverb"),
}


class RoFormerSeparator(WindowedSeparator):
    def __init__(self, model, seconds, outputs, residual, overlap):
        super().__init__(model, model_management.get_torch_device())
        self.segment = seconds * RATE
        self.overlap = overlap
        self.outputs = outputs
        self.stems = (*outputs, residual) if residual else outputs

    @classmethod
    def load(cls, path, overlap):
        if overlap not in (2, 4, 8):
            raise ValueError("Choose an overlap of 2, 4 or 8")
        weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        preset = (metadata or {}).get("roformer")
        if preset is None and Path(path).name in ("MelBandRoformer_fp16.safetensors", "MelBandRoformer_fp32.safetensors"):
            preset = "roformer_mel_kj"
        if preset not in PRESETS:
            raise ValueError("Expected a converted RoFormer separator or a MelBandRoformer FP16 or FP32 checkpoint")
        mel, seconds, outputs, residual = PRESETS[preset]
        with torch.device("meta"):
            model = RoFormer(mel, len(outputs))
        model.load_state_dict(weights, strict=True, assign=True)
        return cls(model, seconds, outputs, residual, overlap)

    def separate(self, waveform, sample_rate):
        tracks = self.render(waveform, sample_rate, self.segment, len(self.outputs), self.overlap)
        if len(self.outputs) == 1:
            tracks = (tracks[0], waveform.cpu().float() - tracks[0])
        return dict(zip(self.stems, tracks))
