import json
import math

import torch
from torch.nn import functional as F

from ... import audio as audio_ops, model_management as mm, utils
from ...audio_encoders.whisper import AudioEncoder, WhisperFeatureExtractor
from ...ops import manual_cast as ops
from ..audio.managed import managed
from .model import HOP, RATE, Singer, Vocos, pitch_bins


from .score import ScoreSinger, align


class SoulX:
    def __init__(self, path, mode="svc"):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("soulx") != mode:
            raise ValueError(f"Expected converted SoulX-Singer {mode} weights")
        self.filters = weights["mel.mel_basis"]
        self.window = weights["mel.hann_window"]
        with torch.device("meta"):
            models = {"vocoder": Vocos()}
            if mode == "svs":
                models["singer"] = ScoreSinger()
                self.phones = {v: i for i, v in enumerate(json.loads(meta["phones"]))}
            else:
                models.update(whisper=AudioEncoder(80, 1500, 512, 8, 6, operations=ops), singer=Singer())
        for name, model in models.items():
            state = {k.removeprefix(name + "."): v for k, v in weights.items() if k.startswith(name + ".")}
            setattr(self, name, managed(model, state))

    def mel(self, wave):
        spec = torch.stft(
            F.pad(wave, (720, 720), mode="reflect"),
            1920,
            HOP,
            window=self.window.to(wave),
            center=False,
            return_complex=True,
        )
        magnitude = (torch.view_as_real(spec).square().sum(-1) + 1e-9).sqrt()
        return ((self.filters.to(wave) @ magnitude).clamp_min(1e-5).log().transpose(1, 2) + 4.92) / math.sqrt(8.14)

    def content(self, wave, frames):
        mono = audio_ops.resample(wave.cpu(), RATE, 16000)
        extractor = WhisperFeatureExtractor(80)
        extractor.n_samples = mono.shape[-1]
        mel = extractor(mono[:, None])
        mel = F.pad(mel, (0, 3000 - mel.shape[-1]))
        return self.whisper.model(mel.to(self.whisper.load_device))[0][:, :frames]

    @torch.inference_mode()
    def sing(self, reference, prompt_score, target_score, control, steps, guidance, seed):
        prompt = align(prompt_score, self.phones)
        target = align(target_score, self.phones)
        if control == "melody" and ("f0" not in prompt or "f0" not in target):
            raise ValueError("Melody mode requires 50 Hz f0 values for reference and target")
        length = prompt["mel2note"].shape[1] * HOP
        if reference.shape[-1] < length or reference.shape[0] != 1:
            raise ValueError("Supply one reference at least as long as its score")
        mm.load_models_gpu([self.singer])
        device = self.singer.load_device
        mel = self.mel(reference[:, :length].to(device))
        model = self.singer.model
        features = model.encode(prompt, target, control, device)
        generated = model.sample(mel, features, steps, guidance, torch.Generator(device=device).manual_seed(seed))
        mm.load_models_gpu([self.vocoder])
        return self.vocoder.model(generated.to(self.vocoder.load_device)).cpu()

    @torch.inference_mode()
    def segment(self, ref, target, ref_pitch, target_pitch, steps, guidance, seed, transpose=0):
        mm.load_models_gpu([self.whisper])
        prompt = self.mel(ref.to(self.singer.load_device))
        frames = prompt.shape[1]
        content = torch.cat((self.content(ref, frames), self.content(target, target_pitch.shape[1])), 1)
        mm.load_models_gpu([self.singer])
        device = self.singer.load_device
        model = self.singer.model
        bins = torch.cat((pitch_bins(ref_pitch[:, :frames]), pitch_bins(target_pitch, transpose)), 1).to(device)
        features = content.to(device) + model.f0_encoder(bins)
        generated = model.sample(prompt, features, steps, guidance, torch.Generator(device=device).manual_seed(seed))
        mm.load_models_gpu([self.vocoder])
        return self.vocoder.model(generated.to(self.vocoder.load_device)).cpu()

    @torch.inference_mode()
    def convert(self, reference, source, pitch, steps, guidance, seed):
        wave, hz = prepare(source, pitch)
        ref, ref_hz = reference
        output = torch.empty_like(wave)
        for index, (start, end) in enumerate(segments(hz[0])):
            left = max(0, start - 25)
            right = min(hz.shape[1], end + 25)
            chunk = self.segment(
                ref,
                wave[:, left * HOP : right * HOP],
                ref_hz,
                hz[:, left:right],
                steps,
                guidance,
                (seed + index) % (1 << 64),
            )
            output[:, start * HOP : end * HOP] = chunk[:, 0, (start - left) * HOP : (end - left) * HOP]
        length = round(source["waveform"].shape[-1] * RATE / source["sample_rate"])
        return {"waveform": output[:, None, :length], "sample_rate": RATE}


def segments(hz):
    start = 0
    while len(hz) - start > 1450:
        middle = start + 1200
        # Prefer a gap in voiced frames, leaving context on both sides.
        voiced = (hz[middle - 210 : middle + 211] > 0).float()
        cost = F.avg_pool1d(voiced[None, None], 21, stride=1).flatten()
        cost += torch.arange(-200, 201).abs() * 0.0001
        end = middle - 200 + int(cost.argmin())
        yield start, end
        start = end
    yield start, len(hz)


def prepare(audio, pitch):
    rate = audio["sample_rate"]
    wave = audio["waveform"]
    if wave.shape[0] != 1 or wave.shape[-1] < rate / 10:
        raise ValueError("Expected one vocal at least 0.1 seconds long")
    if pitch["sample_rate"] != rate or pitch["samples"] != wave.shape[-1]:
        raise ValueError("The pitch track must match the audio length and sample rate")
    mono = audio_ops.resample(wave.cpu().float().mean(1), rate, RATE)
    count = math.ceil(mono.shape[-1] / HOP)
    indices = torch.searchsorted(pitch["positions"].cpu(), torch.arange(count) * rate // 50)
    hz = pitch["hz"].cpu()[indices.clamp_max(len(pitch["hz"]) - 1)]
    return F.pad(mono, (0, count * HOP - mono.shape[-1])), hz[None]
