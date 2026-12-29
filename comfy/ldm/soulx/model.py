"""Pitch-conditioned SoulX singing flow and Vocos waveform decoder."""

import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm, utils
from ...ops import manual_cast as ops
from ...text_encoders.llama import MLP
from ..ace.vae.music_vocoder import ConvNeXtBlock
from ..modules.attention import optimized_attention

RATE = 24000
HOP = 480


def pitch_bins(hz, transpose=0):
    floor = 32.7031956625
    bins = (60 * torch.log2(hz.clamp_min(floor) / floor) + 1).round().long()
    return (bins.clamp(1, 360) + 5 * transpose).clamp(1, 360).masked_fill(hz <= 0, 0)


class Modulation(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_weight = ops.Linear(width, width)

    def forward(self, x, t):
        return self.to_weight(t)[:, None] * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q_proj = ops.Linear(width, width, bias=False)
        self.k_proj = ops.Linear(width, width, bias=False)
        self.v_proj = ops.Linear(width, width, bias=False)
        self.o_proj = ops.Linear(width, width, bias=False)

    def forward(self, x, rotation):
        cos, sin = rotation

        def rotate(value):
            value = value.unflatten(-1, (self.heads, -1))
            a, b = value.chunk(2, dim=-1)
            return (value * cos + torch.cat((-b, a), dim=-1) * sin).flatten(-2)

        q = rotate(self.q_proj(x))
        k = rotate(self.k_proj(x))
        return self.o_proj(optimized_attention(q, k, self.v_proj(x), self.heads))


class Layer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attn = Attention(width, heads)
        self.input_layernorm = Modulation(width)
        self.post_attention_layernorm = Modulation(width)
        self.mlp = MLP(SimpleNamespace(hidden_size=width, intermediate_size=4 * width, mlp_activation="silu"), ops=ops)

    def forward(self, x, t, rotation):
        x = x + self.self_attn(self.input_layernorm(x, t), rotation)
        return x + self.mlp(self.post_attention_layernorm(x, t))


def projection(inputs, width, outputs):
    return nn.Sequential(ops.Linear(inputs, width * 4), nn.SiLU(), ops.Linear(width * 4, outputs))


class Singer(nn.Module):
    def __init__(self, width=1024, heads=16, depth=22):
        super().__init__()
        self.width = width
        self.head_size = width // heads
        self.f0_encoder = ops.Embedding(361, 512)
        self.cond_emb = ops.Linear(512, width)
        self.cond_mlp = projection(width, width, width)
        self.mel_mlp = projection(128, width, width)
        self.mel_out_mlp = projection(width, width, 128)
        self.diff_step_mlp = projection(width, width, width)
        self.layers = nn.ModuleList(Layer(width, heads) for _ in range(depth))
        self.norm = Modulation(width)

    def forward(self, x, t, cond, rotation):
        x = self.mel_mlp(x) + cond
        for layer in self.layers:
            x = layer(x, t, rotation)
        return self.mel_out_mlp(self.norm(x, t))

    def sample(self, prompt, features, steps, guidance, generator):
        device = prompt.device
        length = features.shape[1]
        frames = length - prompt.shape[1]
        x = torch.randn(1, frames, 128, device=device, generator=generator)
        freq = 1 / (10000 ** (torch.arange(0, self.head_size, 2, device=device).float() / self.head_size))
        phase = torch.outer(torch.arange(length, device=device).float(), freq).repeat(1, 2)[:, None]
        rotation = (phase.cos(), phase.sin())
        short = tuple(v[:frames] for v in rotation)
        half = self.width // 2
        times = (torch.arange(steps, device=device) + 0.5) / steps
        angles = torch.outer(times, torch.exp(torch.arange(half, device=device) * (-math.log(10000) / (half - 1))))
        times = self.diff_step_mlp(torch.cat((angles.sin(), angles.cos()), -1))
        context = self.cond_emb(features)
        negative = self.cond_mlp(torch.zeros_like(context[:, :frames])) if guidance else None
        positive = self.cond_mlp(context)
        progress = utils.ProgressBar(steps)
        for t in times.split(1):
            mm.throw_exception_if_processing_interrupted()
            delta = self(torch.cat((prompt, x), 1), t, positive, rotation)[:, -frames:]
            if guidance:
                base = self(x, t, negative, short)
                guided = delta + guidance * (delta - base)
                delta = 0.75 * (guided * delta.std() / guided.std().clamp_min(1e-8)) + 0.25 * guided
            x = x + delta * (1 / steps)
            progress.update(1)
        return x


class Vocos(nn.Module):
    def __init__(self, width=1024, depth=30):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.embed = ops.Conv1d(128, width, 7, padding=3)
        self.backbone.norm = ops.LayerNorm(width, eps=1e-6)
        self.backbone.convnext = nn.Sequential(*(ConvNeXtBlock(width) for _ in range(depth)))
        self.backbone.final_layer_norm = ops.LayerNorm(width, eps=1e-6)
        self.head = nn.Module()
        self.head.out = ops.Linear(width, 1922)
        self.head.istft = nn.Module()
        self.head.istft.register_buffer("window", torch.hann_window(1920))

    def forward(self, mel):
        b = self.backbone
        x = b.norm(b.embed(mel.transpose(1, 2)).transpose(1, 2))
        x = b.convnext(x.transpose(1, 2))
        logmag, phase = self.head.out(b.final_layer_norm(x.transpose(1, 2))).transpose(1, 2).chunk(2, dim=1)
        spec = logmag.exp().clamp_max(100) * torch.complex(phase.cos(), phase.sin())
        window = self.head.istft.window.to(x)[None, :, None]
        frames = torch.fft.irfft(spec, 1920, dim=1) * window

        def fold(value):
            out = F.fold(value, (1, (frames.shape[-1] - 1) * HOP + 1920), (1, 1920), stride=(1, HOP))
            return out.squeeze(2)[..., 720:-720]

        return fold(frames) / fold(window.square().expand_as(frames))
