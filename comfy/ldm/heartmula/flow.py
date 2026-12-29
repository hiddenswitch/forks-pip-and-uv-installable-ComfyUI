"""HeartCodec residual codebooks and two-stage flow estimator."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm
from ...ops import manual_cast as ops


class Projection(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.ffn_1 = ops.Conv1d(channels, width, 3, padding=1)
        self.ffn_2 = ops.Linear(width, width)

    def forward(self, x):
        return self.ffn_2(self.ffn_1(x.transpose(1, 2)).transpose(1, 2) * (3**-0.5))


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self, name, ops.Linear(width, width, bias=False))

    def forward(self, x, rope):
        def rotate(y):
            a, b = y.unflatten(-1, (-1, 2)).unbind(-1)
            cos, sin = rope
            return torch.stack((a * cos - b * sin, b * cos + a * sin), -1).flatten(-2)

        q, k, v = (proj(x).unflatten(-1, (24, -1)).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj))
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        return self.o_proj(y.transpose(1, 2).flatten(2))


class FlowNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return self.weight.to(x) * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn_norm = FlowNorm(width)
        self.mlp_norm = FlowNorm(width)
        self.attn = Attention(width)
        self.mlp = nn.Module()
        hidden = width * 8 // 3
        self.mlp.gate = ops.Linear(width, hidden, bias=False)
        self.mlp.up = ops.Linear(width, hidden, bias=False)
        self.mlp.down = ops.Linear(hidden, width, bias=False)
        self.scale_shift_table = nn.Parameter(torch.empty(6, width))

    def forward(self, x, t, rope):
        shift, scale, gate, bias, gain, weight = (self.scale_shift_table + t).chunk(6, dim=1)
        x = x + gate * self.attn(self.attn_norm(x) * (1 + scale) + shift, rope)
        y = self.mlp_norm(x) * (1 + gain) + bias
        return x + weight * self.mlp.down(F.silu(self.mlp.gate(y)) * self.mlp.up(y))


class TimeCondition(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Module()
        self.emb.timestep_embedder = nn.Module()
        self.emb.timestep_embedder.linear_1 = ops.Linear(512, width)
        self.emb.timestep_embedder.linear_2 = ops.Linear(width, width)
        self.linear = ops.Linear(width, width * 6)

    def forward(self, t):
        layers = self.emb.timestep_embedder
        time = layers.linear_2(F.silu(layers.linear_1(t)))
        return time[:, None], self.linear(F.silu(time)).unflatten(-1, (6, -1))


class Estimator(nn.Module):
    def __init__(self, width=1536, depths=(24, 6)):
        super().__init__()
        self.proj_in = Projection(1024, width)
        self.connection_proj = Projection(1024 + width, width * 2)
        self.proj_out = Projection(width * 2, 256)
        for suffix, dim, count in zip(("", "_2"), (width, width * 2), depths):
            setattr(self, "transformer_blocks" + suffix, nn.ModuleList(Block(dim) for _ in range(count)))
            setattr(self, "adaln_single" + suffix, TimeCondition(dim))
            setattr(self, "scale_shift_table" + suffix, nn.Parameter(torch.empty(2, dim)))

    @staticmethod
    def stage(x, t, layers, embedding, table):
        width = x.size(-1)
        head = width // 24
        freqs = 1 / (10000 ** (torch.arange(0, head, 2, device=x.device, dtype=x.dtype) / head))
        phase = torch.arange(x.size(1), device=x.device, dtype=x.dtype)[:, None] * freqs
        rope = phase.cos(), phase.sin()
        time, modulation = embedding(t)
        for layer in layers:
            x = layer(x, modulation, rope)
        shift, scale = (table + time).chunk(2, dim=1)
        return F.layer_norm(x, (width,), eps=1e-6) * (1 + scale) + shift

    def forward(self, x, time):
        phase = time[:, None] * torch.exp(-math.log(10000) * torch.arange(256, device=x.device) / 256) * 1000
        t = torch.cat((phase.cos(), phase.sin()), 1).to(x.dtype)
        y = self.stage(self.proj_in(x), t, self.transformer_blocks, self.adaln_single, self.scale_shift_table)
        z = self.connection_proj(torch.cat((x, y), -1))
        return self.proj_out(self.stage(z, t, self.transformer_blocks_2, self.adaln_single_2, self.scale_shift_table_2))


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("codebooks", torch.empty(8, 8192, 32))
        self.project_out = ops.Linear(32, 512)
        self.cond_feature_emb = ops.Linear(512, 512)
        self.estimator = Estimator()

    def forward(self, codes, noise, previous, steps, guidance):
        embeddings = self.codebooks[torch.arange(8, device=codes.device)[:, None], codes].sum(0)
        condition = self.cond_feature_emb(self.project_out(embeddings[None])).repeat_interleave(2, dim=1)
        context = torch.zeros_like(noise)
        overlap = 0 if previous is None else previous.size(1)
        if overlap:
            context[:, :overlap] = previous
        x = noise.clone()
        times = torch.linspace(0, 1, steps + 1, device=x.device)
        for start, end in zip(times, times[1:]):
            mm.throw_exception_if_processing_interrupted()
            if overlap:
                x[:, :overlap] = (1 - (1 - 1e-6) * start) * noise[:, :overlap] + start * previous
            if guidance > 1:
                batch = torch.cat(
                    (x.repeat(2, 1, 1), context.repeat(2, 1, 1), torch.cat((torch.zeros_like(condition), condition))), 2
                )
                uncond, cond = self.estimator(batch, start.repeat(2)).chunk(2)
                delta = uncond + guidance * (cond - uncond)
            else:
                delta = self.estimator(torch.cat((x, context, condition), 2), start[None])
            x = x + (end - start) * delta
        if overlap:
            x[:, :overlap] = previous
        return x
