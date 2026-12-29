"""Seed-VC and YingMusic-SVC flow transformer and pitch conditioning."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm, utils
from ...ops import manual_cast as ops
from ..modules.attention import optimized_attention


def quantize(f0):
    minimum = 1127 * math.log(1 + 50 / 700)
    scale = 254 / (1127 * math.log(1 + 1100 / 700) - minimum)
    mel = 1127 * (1 + f0 / 700).log()
    bins = (mel * scale - (minimum * scale - 1)).round().long()
    return bins.clamp_min(1).masked_fill(bins >= 256, 0)


class Regulator(nn.Module):
    def __init__(self, residual, width=768):
        super().__init__()
        self.content_in_proj = ops.Linear(width, width)
        self.f0_embedding = ops.Embedding(256, width)
        layers = []
        for _ in range(4):
            layers.extend((ops.Conv1d(width, width, 3, padding=1), ops.GroupNorm(1, width), nn.Mish()))
        self.model = nn.Sequential(*layers, ops.Conv1d(width, width, 1))
        self.residual = residual
        if residual:
            self.f0_to_style_proj = ops.Linear(width, 192)
            self.f02style_mlp = nn.Sequential(ops.Linear(384, 192), nn.Mish(), ops.Linear(192, 192))
            self.register_buffer("residual_alpha", torch.empty(()))

    def forward(self, content, hz, frames, style):
        def resize(x):
            return F.interpolate(x.transpose(1, 2).contiguous(), size=frames, mode="nearest")

        x = resize(self.content_in_proj(content))
        pitch = resize(self.f0_embedding(quantize(hz)))
        features = self.model(x + pitch).transpose(1, 2)
        if self.residual:

            def rms(x):
                return x.square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt()

            projected = self.f0_to_style_proj(pitch.transpose(1, 2))
            offset = self.f02style_mlp(torch.cat((style[:, None].expand(-1, frames, -1), projected), -1)).tanh()
            ratio = self.residual_alpha.to(style) * rms(style)[:, None] / rms(offset).mean(1, keepdim=True)
            offset = offset * ratio.clamp_max(1) * resize((hz > 0).float().unsqueeze(-1)).transpose(1, 2)
            return features, offset
        return features, None


class AdaptiveNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.project_layer = ops.Linear(width, width * 2)
        self.norm = ops.RMSNorm(width, eps=1e-5)

    def forward(self, x, time):
        scale, bias = self.project_layer(time).chunk(2, -1)
        return scale * self.norm(x) + bias


class Block(nn.Module):
    def __init__(self, width, hidden, heads, skip):
        super().__init__()
        self.heads = heads
        self.attention_norm = AdaptiveNorm(width)
        self.ffn_norm = AdaptiveNorm(width)
        self.attention = nn.Module()
        self.attention.wqkv = ops.Linear(width, 3 * width, bias=False)
        self.attention.wo = ops.Linear(width, width, bias=False)
        self.feed_forward = nn.Module()
        self.feed_forward.w1 = ops.Linear(width, hidden, bias=False)
        self.feed_forward.w3 = ops.Linear(width, hidden, bias=False)
        self.feed_forward.w2 = ops.Linear(hidden, width, bias=False)
        if skip:
            self.skip_in_linear = ops.Linear(2 * width, width)

    def forward(self, x, time, rotation, skip):
        if skip is not None:
            x = self.skip_in_linear(torch.cat((x, skip), -1))
        cos, sin = rotation

        def rotate(value):
            a, b = value.unflatten(-1, (self.heads, -1, 2)).unbind(-1)
            return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(2)

        q, k, v = self.attention.wqkv(self.attention_norm(x, time)).chunk(3, -1)
        x = x + self.attention.wo(optimized_attention(rotate(q), rotate(k), v, self.heads))
        mlp = self.feed_forward
        h = self.ffn_norm(x, time)
        return x + mlp.w2(F.silu(mlp.w1(h)) * mlp.w3(h))


class Flow(nn.Module):
    def __init__(self, width=768, hidden=2048, heads=12, depth=17):
        super().__init__()
        self.head_size = width // heads
        self.cond_projection = ops.Linear(width, width)
        self.cond_x_merge_linear = ops.Linear(128 * 2 + width + 192, width)
        self.t_embedder = nn.Module()
        self.t_embedder.mlp = nn.Sequential(ops.Linear(256, width), nn.SiLU(), ops.Linear(width, width))
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(Block(width, hidden, heads, i > depth // 2) for i in range(depth))
        self.transformer.norm = AdaptiveNorm(width)
        self.final_mlp = nn.Sequential(ops.Linear(width, width), nn.SiLU(), ops.Linear(width, 128))

    def forward(self, x, context, time, rotation):
        x = self.cond_x_merge_linear(torch.cat((x, context), -1))
        stack = []
        mid = len(self.transformer.layers) // 2
        for i, layer in enumerate(self.transformer.layers):
            x = layer(x, time, rotation, stack.pop() if i > mid else None)
            if i < mid:
                stack.append(x)
        return self.final_mlp(self.transformer.norm(x, time)).transpose(1, 2)

    def sample(self, features, offset, style, mel, steps, guidance, seed):
        device = features.device
        length = features.shape[1]
        start = mel.shape[-1]
        x = torch.randn(1, 128, length, device=device, generator=torch.Generator(device=device).manual_seed(seed))
        x[:, :, :start] = 0
        prompt = F.pad(mel, (0, length - start)).transpose(1, 2)
        timbre = style[:, None].expand(-1, length, -1)
        if offset is not None:
            timbre = timbre + offset

        def pair(value):
            return torch.cat((value, torch.zeros_like(value))) if guidance else value

        context = torch.cat((pair(prompt), self.cond_projection(pair(features)), pair(timbre)), dim=-1)
        freq = 1 / (10000 ** (torch.arange(0, self.head_size, 2).float() / self.head_size))
        phase = torch.outer(torch.arange(length).float(), freq)[:, None]
        rotation = (phase.cos().to(device), phase.sin().to(device))
        times = torch.linspace(0, 1, steps + 1, device=device)
        angles = torch.outer(
            1000 * times[:-1], torch.exp(-math.log(10000) * torch.arange(128).float() / 128).to(device)
        )
        times_emb = self.t_embedder.mlp(torch.cat((angles.cos(), angles.sin()), 1))
        progress = utils.ProgressBar(steps)
        for dt, t in zip(times.diff(), times_emb):
            mm.throw_exception_if_processing_interrupted()
            delta = self(
                x.transpose(1, 2).expand(context.shape[0], -1, -1),
                context,
                t.view(1, 1, -1).expand(context.shape[0], -1, -1),
                rotation,
            )
            if guidance:
                pos, neg = delta.chunk(2)
                delta = (1 + guidance) * pos - guidance * neg
            x = x + dt * delta
            x[:, :, :start] = 0
            progress.update(1)
        return x[:, :, start:]
