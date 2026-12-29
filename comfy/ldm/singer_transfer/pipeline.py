"""Offline singing timbre transfer with separate speaker, content, flow and vocoder patchers."""

import torch
from torch.nn import functional as F

from ... import audio, model_management as mm, utils
from ...audio_encoders.whisper import AudioEncoder, WhisperFeatureExtractor
from ...ops import manual_cast as ops
from ..audio.managed import managed
from ..audio.sonicmaster import stitch
from ..mmaudio.vae.bigvgan import BigVGANVocoder
from .flow import Flow, Regulator
from .speaker import Speaker, fbank

RATE = 44100
HOP = 512
VOCODER = dict(
    num_mels=128,
    resblock="1",
    upsample_rates=[8, 4, 2, 2, 2, 2],
    upsample_kernel_sizes=[16, 8, 4, 4, 4, 4],
    upsample_initial_channel=1536,
    resblock_kernel_sizes=[3, 7, 11],
    resblock_dilation_sizes=[[1, 3, 5]] * 3,
    use_tanh_at_final=False,
    use_bias_at_final=False,
    activation="snakebeta",
    snake_logscale=True,
)


def prepare(recording, track):
    rate = recording["sample_rate"]
    wave = recording["waveform"]
    if wave.shape[0] != 1 or wave.shape[-1] < rate / 4:
        raise ValueError("Supply a single recording of at least 250 ms")
    if track["samples"] != wave.shape[-1] or track["sample_rate"] != rate:
        raise ValueError("Pitch track must match the original audio")
    mono = audio.resample(wave.cpu().float().mean(1), rate, RATE)
    return mono, track["hz"].cpu()[None]


def spectrogram(wave):
    padded = F.pad(wave, (768, 768), mode="reflect")
    spec = torch.stft(
        padded, 2048, HOP, window=torch.hann_window(2048, device=wave.device), center=False, return_complex=True
    )
    power = torch.view_as_real(spec).square().sum(-1)
    filters = audio.MelScale(128, RATE, 0, RATE // 2, 1025).to(wave.device)
    return filters((power + 1e-9).sqrt()).clamp_min(1e-5).log()


def windows(length):
    size = 25 * RATE
    start = 0
    while True:
        end = min(length, start + size)
        yield start, end
        if end == length:
            break
        start = end - RATE


class Transfer:
    def __init__(self, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        variant = (meta or {}).get("singer_transfer")
        if variant not in ("yingmusic", "seed_vc"):
            raise ValueError("Expected converted Seed-VC or YingMusic-SVC weights")
        self.variant = variant
        with torch.device("meta"):
            models = dict(
                speaker=Speaker(),
                whisper=AudioEncoder(80, 1500, 768, 12, 12, operations=ops),
                regulator=Regulator(variant == "yingmusic"),
                flow=Flow(),
                vocoder=BigVGANVocoder(VOCODER),
            )
        for name, model in models.items():
            state = {k.removeprefix(name + "."): v for k, v in weights.items() if k.startswith(name + ".")}
            setattr(self, name, managed(model, state))

    def condition(self, wave, hz, style=None):
        device = self.whisper.load_device
        mono = audio.resample(wave.to(device), RATE, 16000)
        if style is None:
            mm.load_models_gpu([self.speaker])
            style = self.speaker.model(fbank(mono.to(self.speaker.load_device)))
        mel = WhisperFeatureExtractor(80)(mono[:, None].cpu()).to(device)
        mm.load_models_gpu([self.whisper])
        content = self.whisper.model(mel)[0][:, : mono.shape[-1] // 320 + 1]
        mm.load_models_gpu([self.regulator])
        device = self.regulator.load_device
        cond, offset = self.regulator.model(content.to(device), hz.to(device), wave.shape[-1] // HOP, style.to(device))
        return cond, offset, style

    @torch.inference_mode()
    def reference(self, wave, hz):
        if wave.shape[-1] > 30 * RATE:
            raise ValueError("Use at most 30 seconds of isolated singer reference")
        cond, offset, style = self.condition(wave, hz)
        mel = spectrogram(wave.to(self.flow.load_device))
        return self.variant, cond.cpu(), offset.cpu() if offset is not None else None, style.cpu(), mel.cpu()

    @torch.inference_mode()
    def convert(self, reference, wave, hz, steps, guidance, seed):
        variant, ref, ref_offset, style, mel = reference
        if variant != self.variant:
            raise ValueError("Encode reference and source with the same singer transfer model")
        result = torch.zeros(1, 1, wave.shape[-1])
        previous = 0
        for i, (start, end) in enumerate(windows(wave.shape[-1])):
            mm.throw_exception_if_processing_interrupted()
            lo = start * hz.size(-1) // wave.size(-1)
            hi = end * hz.size(-1) // wave.size(-1)
            source, offset, _ = self.condition(wave[:, start:end], hz[:, lo:hi], style)
            device = self.flow.load_device
            context = torch.cat((ref.to(device), source.to(device)), 1)
            if offset is not None:
                offset = torch.cat((ref_offset.to(device), offset.to(device)), 1)
            mm.load_models_gpu([self.flow])
            pred = self.flow.model.sample(
                context, offset, style.to(device), mel.to(device), steps, guidance, (seed + i) % (1 << 64)
            )
            mm.load_models_gpu([self.vocoder], memory_required=4 * 1024**3)
            chunk = self.vocoder.model(pred.to(self.vocoder.load_device)).cpu()
            previous = stitch(result, chunk, start, previous)
        return {"waveform": result, "sample_rate": RATE}
