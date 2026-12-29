"""MOSS SoundEffect v2.0 with native Wan blocks, Qwen3 and continuous DAC."""

import html
import math

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm, utils
from ...ops import manual_cast as ops
from ...text_encoders.llama import Llama2_, Qwen3_2B_ACE15_lm_Config
from ..flux.math import rope
from ..minimax_music.dav import Snake1d
from ..wan.model import Head, WanAttentionBlock
from .managed import managed

RATE = 48000
TOKENS = 1500


class Transformer(nn.Module):
    def __init__(self, width=1536, heads=12, hidden=8960, depth=30, context=2048, channels=128):
        super().__init__()
        self.head_size = width // heads
        self.patch_embedding = ops.Conv1d(channels, width, 1)
        self.text_embedding = nn.Sequential(
            ops.Linear(context, width), nn.GELU(approximate="tanh"), ops.Linear(width, width)
        )
        self.time_embedding = nn.Sequential(ops.Linear(256, width), nn.SiLU(), ops.Linear(width, width))
        self.time_projection = nn.Sequential(nn.SiLU(), ops.Linear(width, width * 6))
        settings = {"operations": ops}
        self.blocks = nn.ModuleList(
            WanAttentionBlock("t2v_cross_attn", width, hidden, heads, cross_attn_norm=True, operation_settings=settings)
            for _ in range(depth)
        )
        self.head = Head(width, channels, (1,), operation_settings=settings)

    def forward(self, x, time, context, freqs):
        t = self.time_embedding(time)
        e = self.time_projection(t).unflatten(1, (6, -1))
        x = self.patch_embedding(x).transpose(1, 2)
        for i, block in enumerate(self.blocks):
            if i % 5 == 0:
                mm.throw_exception_if_processing_interrupted()
            x = block(x, e, freqs, context)
        return self.head(x, t).transpose(1, 2)


def snake(width):
    return Snake1d(width, None, None)


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.block = nn.Sequential(
            snake(width),
            ops.Conv1d(width, width, 7, padding=3 * dilation, dilation=dilation),
            snake(width),
            ops.Conv1d(width, width, 1),
        )

    def forward(self, x):
        return x + self.block(x)


class Upsample(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.block = nn.Sequential(
            snake(width * 2),
            ops.ConvTranspose1d(
                width * 2, width, 2 * stride, stride=stride, padding=math.ceil(stride / 2), output_padding=stride % 2
            ),
            *(Residual(width, d) for d in (1, 3, 9)),
        )

    def forward(self, x):
        mm.throw_exception_if_processing_interrupted()
        return self.block(x)


class Decoder(nn.Module):
    def __init__(self, width=2048, channels=128):
        super().__init__()
        self.post_quant_conv = ops.Conv1d(channels, channels, 1)
        self.decoder = nn.Sequential(
            ops.Conv1d(channels, width, 7, padding=3),
            *(Upsample(width >> i, stride) for i, stride in enumerate((8, 5, 4, 3, 2), 1)),
            snake(width // 32),
            ops.Conv1d(width // 32, 1, 7, padding=3),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.decoder(self.post_quant_conv(x))


def schedule(steps, shift):
    grid = torch.linspace(1, 0, steps + 1)
    sigmas = shift * grid / (1 + (shift - 1) * grid)
    phase = torch.outer((sigmas[:-1] * 1000).double(), 10000 ** (-torch.arange(128, dtype=torch.float64) / 128))
    return sigmas, torch.cat((phase.cos(), phase.sin()), dim=1).float()


class SoundEffect:
    def __init__(self, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("moss_sfx") != "2":
            raise ValueError("Expected converted MOSS SoundEffect v2 weights")
        self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        with torch.device("meta"):
            models = {
                "text": Llama2_(Qwen3_2B_ACE15_lm_Config(vocab_size=151936), ops=ops),
                "dit": Transformer(),
                "codec": Decoder(),
            }
        for name, model in models.items():
            state = {k.removeprefix(name + "."): v for k, v in weights.items() if k.startswith(name + ".")}
            setattr(self, name, managed(model, state))

    def encode(self, prompt):
        prompt = " ".join(html.unescape(html.unescape(prompt)).split())
        tokens = self.tokenizer.encode(prompt).ids
        if len(tokens) > 512:
            raise ValueError("MOSS prompts including duration must fit 512 tokens")
        if not tokens:
            return torch.zeros(1, 512, 2048)
        ids = torch.tensor([tokens], device=self.text.load_device)
        return F.pad(self.text.model(ids, dtype=torch.float32)[0], (0, 0, 0, 512 - len(tokens)))

    @torch.inference_mode()
    def generate(self, prompt, negative, seconds, seed, steps, guidance, shift):
        mm.load_models_gpu([self.text])
        positive = self.encode(f"{prompt.strip()} duration: {seconds:.1f}s")
        negative = self.encode(negative) if guidance != 1 else None
        mm.load_models_gpu([self.dit])
        device = self.dit.load_device
        model = self.dit.model
        pos = model.text_embedding(positive.to(device))
        neg = model.text_embedding(negative.to(device)) if negative is not None else None
        freqs = rope(torch.arange(TOKENS, device=device)[None], model.head_size, 10000).unsqueeze(2)
        sigmas, times = schedule(steps, shift)
        times = times.to(device)
        x = torch.randn(1, 128, TOKENS, generator=torch.Generator().manual_seed(seed)).to(device)
        progress = utils.ProgressBar(steps)
        for i, time in enumerate(times.split(1)):
            delta = model(x, time, pos, freqs)
            if neg is not None:
                base = model(x, time, neg, freqs)
                delta = base + guidance * (delta - base)
            x = x + delta * (sigmas[i + 1] - sigmas[i])
            progress.update(1)
        mm.load_models_gpu([self.codec], memory_required=3 * 1024**3)
        return self.codec.model(x.to(self.codec.load_device))[..., : int(seconds * RATE)].cpu().contiguous()
