import math

import torch
from tokenizers import Tokenizer

from ... import audio, model_management, ops, utils
from ...model_patcher import get_model_patcher_class
from ...text_encoders.t5 import T5
from .codec import HOP, RATE, Codec
from .transformer import Separator

VARIANTS = {"sam-audio-small": (1536, 12), "sam-audio-base": (2048, 16), "sam-audio-large": (2816, 22)}
T5_CONFIG = dict(
    d_model=768,
    d_kv=64,
    num_heads=12,
    d_ff=3072,
    num_layers=12,
    dense_act_fn="relu",
    is_gated_act=False,
    model_type="t5",
    vocab_size=32128,
)


def parse_anchors(spec, frames):
    result = torch.zeros(1, frames, dtype=torch.long)
    for row in spec.splitlines():
        if not row.strip():
            continue
        fields = row.split()
        if len(fields) != 3 or fields[0] not in ("+", "-"):
            raise ValueError("Enter one time hint per line, e.g. + 1.5 3 or - 5 6.5")
        start, end = map(float, fields[1:])
        if not (0 <= start < end and math.isfinite(end)):
            raise ValueError("Time hints require a nonnegative start and a later finite end")
        first, last = (math.ceil(t * RATE / HOP) for t in (start, end))
        if first >= min(last, frames):
            raise ValueError("Time hint selects no frames in this recording")
        result[:, first:last] = 1 if fields[0] == "+" else 2
    return result


def midpoint(model, x, condition, steps, progress):
    dt = 1 / steps
    for i in range(steps):
        model_management.throw_exception_if_processing_interrupted()
        t = x.new_full((1,), i / steps)
        mid = x + model(x, t, *condition) * (dt / 2)
        x = x + dt * model(mid, t + dt / 2, *condition)
        progress.update(1)
    return x


class SAMAudio:
    def __init__(self, tokenizer, text, codec, network):
        self.tokenizer = tokenizer
        self.text = text
        self.codec = codec
        self.network = network

    @classmethod
    def load(cls, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        variant = (meta or {}).get("sam_audio")
        if variant not in VARIANTS:
            raise ValueError("Expected a converted SAM Audio checkpoint")
        tokenizer = Tokenizer.from_str(meta["tokenizer"])
        tokenizer.enable_truncation(max_length=512)
        with torch.device("meta"):
            text = T5(T5_CONFIG, torch.float32, "meta", ops.manual_cast)
            codec = Codec()
            network = Separator(*VARIANTS[variant])

        def patch(model, prefix):
            state = {k[len(prefix) :]: weights.pop(k) for k in list(weights) if k.startswith(prefix)}
            model.load_state_dict(state, strict=True, assign=True)
            model.eval().requires_grad_(False)
            patcher = get_model_patcher_class()(
                model,
                load_device=model_management.get_torch_device(),
                offload_device=model_management.unet_offload_device(),
            )
            model_management.archive_model_dtypes(model)
            return patcher

        return cls(tokenizer, patch(text, "text."), patch(codec, "audio_codec."), patch(network, ""))

    @torch.inference_mode()
    def extract(self, wave, rate, prompt, anchors, seed, steps, window_seconds):
        if not prompt.strip():
            raise ValueError("Describe the sound to isolate")
        if wave.ndim != 3 or wave.size(1) not in (1, 2) or not wave.size(0) or not wave.size(-1) or rate <= 0:
            raise ValueError("Expected nonempty mono or stereo audio")
        if not 1 <= steps <= 100 or not 2 <= window_seconds <= 60:
            raise ValueError("Choose 1 to 100 midpoint steps and 2 to 60 second windows")
        device = self.text.load_device
        mono = audio.resample(wave.float().cpu().mean(1, keepdim=True), rate, RATE)
        length = mono.size(-1)
        frames = math.ceil(length / HOP)
        hints = parse_anchors(anchors, frames)
        segment = min(frames, window_seconds * RATE // HOP)
        last = frames - segment
        starts = [*range(0, last, max(1, segment * 3 // 4)), last]
        progress = utils.ProgressBar(len(starts) * wave.size(0) * (steps + 2))
        model_management.load_models_gpu([self.text])
        ids = torch.tensor([self.tokenizer.encode(prompt).ids], device=device)
        text = self.text.model(ids, None)[0].cpu()
        rng = torch.Generator(device="cpu").manual_seed(seed)
        mark_rng = torch.Generator(device="cpu").manual_seed((seed + 1) % (2**64))
        # Group windows by stage so low-VRAM machines only swap weights at stage boundaries.
        model_management.load_models_gpu([self.codec])
        windows = []
        for b, signal in enumerate(mono):
            for start in starts:
                model_management.throw_exception_if_processing_interrupted()
                clip = signal[None, :, start * HOP : (start + segment) * HOP].to(device)
                with torch.backends.cudnn.flags(enabled=False):
                    features = self.codec.model.encode(clip).transpose(1, 2)
                windows.append((b, start, features.cpu()))
                progress.update(1)
        model_management.load_models_gpu([self.network])
        noise = torch.randn(wave.size(0), frames, 256, generator=rng)
        estimates = []
        for b, start, z in windows:
            region = slice(start, start + segment)
            x = noise[b : b + 1, region].to(device)
            cond = (z.to(device).repeat(1, 1, 2), text.to(device), hints[:, region].to(device))
            combined = midpoint(self.network.model, x, cond, steps, progress)
            estimates.append((b, start, combined.transpose(1, 2).reshape(2, 128, segment).cpu()))
        model_management.load_models_gpu([self.codec])
        result = torch.zeros(wave.size(0), 2, frames * HOP)
        weights = torch.zeros(wave.size(0), 1, frames * HOP)
        window = torch.hann_window(segment * HOP).clamp_min_(0.01) if len(starts) > 1 else torch.ones(segment * HOP)
        messages = torch.randint(0, 2, (wave.size(0), 2, 16), generator=mark_rng)
        for b, start, latent in estimates:
            model_management.throw_exception_if_processing_interrupted()
            with torch.backends.cudnn.flags(enabled=False):
                decoded = self.codec.model.decode(latent.to(device), messages[b]).cpu()
            span = slice(start * HOP, (start + segment) * HOP)
            result[b, :, span] += decoded[:, 0] * window
            weights[b, :, span] += window
            progress.update(1)
        result = audio.resample((result / weights)[..., :length], RATE, rate)[..., : wave.size(-1)]
        return result[:, 0:1].contiguous(), result[:, 1:2].contiguous()
