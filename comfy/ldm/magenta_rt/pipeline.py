"""Accompaniment rendered as an isolated, latency-compensated track."""

import torch
from torch.nn import functional as F

from ... import audio, model_management as mm, utils
from ..audio.managed import managed
from .codec import SpectroStreamDecoder, SpectroStreamEncoder, codes_to_embeddings, rvq_encode
from .model import MRT3Depthformer, build_conditioning

FRAME = 1920
RATE = 48000


def component(state, name):
    return {k.removeprefix(name + "."): v for k, v in state.items() if k.startswith(name + ".")}


class MagentaRT:
    def __init__(self, path):
        state, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("magenta_rt") != "3-a2a":
            raise ValueError("Expected converted Magenta RealTime 3 weights")
        with torch.device("meta"):
            model = MRT3Depthformer()
        self.model = managed(model, component(state, "model"))
        enc, dec = component(state, "encoder"), component(state, "decoder")
        if len(enc) != 49 or len(dec) != 48:
            raise ValueError("Incomplete SpectroStream weights")
        self.encoder = managed(SpectroStreamEncoder(component(enc, "w")), enc)
        self.decoder = managed(SpectroStreamDecoder(component(dec, "w")), dec)

    def encode(self, wave, progress):
        mm.load_models_gpu([self.encoder])
        encoder = self.encoder.model
        frames = []
        for end in range(2 * FRAME, wave.size(1) + 1, FRAME):
            mm.throw_exception_if_processing_interrupted()
            window = wave[:, max(0, end - 12 * FRAME) : end].to(self.encoder.load_device)
            features = encoder.forward_features(window)
            frames.append(rvq_encode(features, encoder.quantizer, 8)[0, -2])
            progress.update(1)
        return torch.stack(frames), encoder.quantizer[:12].cpu()

    def generate(
        self, source, progress, role, seed, temperature, top_k, style, audio_guidance, role_guidance, style_guidance
    ):
        mm.load_models_gpu([self.model])
        device = self.model.load_device
        model = self.model.model
        cfg = model.cfg
        rng = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)
        params = [torch.tensor([v], device=device) for v in (temperature, top_k, 1.0)]
        scales = (style_guidance, audio_guidance, role_guidance)
        base = torch.tensor(
            [build_conditioning(cfg, style, None, role, *scales), build_conditioning(cfg, None, None, None, *scales)],
            device=device,
        )[:, None, :]
        guide = torch.tensor([-0.7, -0.7, 3.0], device=device)
        state = model.init_state(2, device, model.embedding.dtype)
        output = []
        spec = cfg.regular[0]
        start = cfg.musiccoca_levels
        for tokens in source.to(device):
            mm.throw_exception_if_processing_interrupted()
            base[:, :, start : start + spec.channels] = tokens + spec.offset
            codes, state = model.step(base, state, *params, generator=rng, guidance=guide)
            output.append(codes[0, 0])
            progress.update(1)
        return torch.stack(output)

    def decode(self, codes, quantizer, progress):
        mm.load_models_gpu([self.decoder])
        device = self.decoder.load_device
        cfg = self.model.model.cfg
        raw = (codes.to(device) - cfg.num_reserved_tokens) % cfg.codebook_size
        embeddings = codes_to_embeddings(raw[None], quantizer.to(device))
        state = {}
        output = []
        for frame in embeddings.split(1, dim=1):
            mm.throw_exception_if_processing_interrupted()
            wave = self.decoder.model.decode_streaming(frame, state)
            output.append(wave.cpu())
            progress.update(1)
        return torch.cat(output, dim=1).transpose(1, 2) * 0.5

    @torch.inference_mode()
    def accompany(self, waveform, rate, **controls):
        if waveform.ndim != 3 or waveform.shape[0] != 1 or waveform.size(1) not in (1, 2) or not waveform.numel():
            raise ValueError("Expected a single nonempty mono or stereo recording")
        source = audio.resample(waveform.cpu().float(), rate, RATE)
        # One frame each of encoder and decoder lookahead. Flush both at the tail.
        count = (source.size(-1) + FRAME - 1) // FRAME
        wave = F.pad(source.expand(-1, 2, -1), (0, (count + 2) * FRAME - source.size(-1))).transpose(1, 2)
        progress = utils.ProgressBar((count + 1) * 3)
        tokens, quantizer = self.encode(wave, progress)
        codes = self.generate(tokens, progress, **controls)
        track = self.decode(codes, quantizer, progress)[..., : source.size(-1)]
        return audio.resample(track, RATE, rate)[..., : waveform.size(-1)].contiguous()
