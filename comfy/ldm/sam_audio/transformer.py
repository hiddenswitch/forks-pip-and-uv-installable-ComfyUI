"""Text and time-conditioned SAM Audio velocity network."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x):
        z = x.float()
        return (z * (z.square().mean(-1, keepdim=True) + 1e-5).rsqrt() * self.weight.to(z)).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, inputs, width, hidden=None):
        super().__init__()
        hidden = hidden or width
        self.w1 = ops.Linear(inputs, hidden, bias=False)
        self.w2 = ops.Linear(hidden, width, bias=False)
        self.w3 = ops.Linear(inputs, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rotate(x, rotation):
    paired = x.unflatten(-1, (-1, 2)).unsqueeze(-2)
    return (paired * rotation).sum(-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, width, head_size):
        super().__init__()
        self.head_size = head_size
        self.wq, self.wk, self.wv, self.wo = (ops.Linear(width, width, bias=False) for _ in range(4))
        self.q_norm = Norm(head_size)
        self.k_norm = Norm(head_size)

    def forward(self, x, context, rotation=None):
        def heads(t):
            return t.unflatten(-1, (self.head_size, -1)).permute(0, 3, 1, 2)

        q = self.q_norm(heads(self.wq(x)))
        k = self.k_norm(heads(self.wk(context)))
        v = heads(self.wv(context))
        if rotation is not None:
            q, k = rotate(q, rotation), rotate(k, rotation)
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.wo(attended.transpose(1, 2).flatten(2))


class Block(nn.Module):
    def __init__(self, width, head_size):
        super().__init__()
        self.scale_shift_table = nn.Parameter(torch.empty(6, width))
        self.attention_norm = Norm(width)
        self.ffn_norm = Norm(width)
        self.attention = Attention(width, head_size)
        self.cross_attention = Attention(width, head_size)
        hidden = math.ceil(int(8 * width / 3) / 64) * 64
        self.feed_forward = SwiGLU(width, width, hidden)

    def forward(self, x, t, memory, rotation):
        bias, scale, gate, ff_bias, ff_scale, ff_gate = (self.scale_shift_table.to(t) + t).chunk(6, dim=1)
        y = self.attention_norm(x) * (1 + scale) + bias
        x = x + gate * self.attention(y, y, rotation)
        x = x + self.cross_attention(x, memory)
        return x + ff_gate * self.feed_forward(self.ffn_norm(x) * (1 + ff_scale) + ff_bias)


class ConvBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.groupnorm = ops.GroupNorm(1, width)
        self.project = ops.Conv1d(width, width, 3, padding=1)

    def forward(self, x):
        return self.project(F.silu(self.groupnorm(x)))


class Transformer(nn.Module):
    def __init__(self, width, depth, head_size):
        super().__init__()
        self.x_embedder = nn.Module()
        self.x_embedder.block = nn.Module()
        self.x_embedder.block.block1 = ConvBlock(width)
        self.x_embedder.block.block2 = ConvBlock(width)
        self.y_embedder = nn.Module()
        self.y_embedder.projection = SwiGLU(width, width)
        self.t_embedder = nn.Module()
        self.t_embedder.projection = SwiGLU(256, width)
        self.t_block = ops.Linear(width, 6 * width)
        self.layers = nn.ModuleList(Block(width, head_size) for _ in range(depth))
        self.final_layer_scale_shift_table = nn.Parameter(torch.empty(2, width))
        self.norm = Norm(width)
        self.output = ops.Linear(width, 256, bias=False)
        with torch.device("cpu"):
            self.register_buffer(
                "frequencies", 1.0 / (20000 ** (torch.arange(0, head_size, 2).float() / head_size)), persistent=False
            )
            self.register_buffer(
                "time_freqs", torch.exp(-math.log(10000) * torch.arange(128).float() / 128), persistent=False
            )

    def forward(self, x, time, memory):
        conv = self.x_embedder.block
        x = (conv.block2(conv.block1(x.transpose(1, 2))) + x.transpose(1, 2)).transpose(1, 2)
        phase = torch.outer(time.float(), self.time_freqs.to(time.device))
        t = self.t_embedder.projection(torch.cat((phase.cos(), phase.sin()), dim=-1).to(x.dtype))
        controls = self.t_block(F.silu(t)).unflatten(-1, (6, -1))
        context = self.y_embedder.projection(memory)
        angles = torch.outer(torch.arange(x.size(1), device="cpu").float(), self.frequencies.cpu())
        c, s = angles.cos(), angles.sin()
        rotation = torch.stack((c, -s, s, c), dim=-1).unflatten(-1, (2, 2)).to(x.device)
        for layer in self.layers:
            x = layer(x, controls, context, rotation)
        bias, scale = (self.final_layer_scale_shift_table.to(t) + t[:, None]).chunk(2, dim=1)
        return self.output(self.norm(x) * (1 + scale) + bias)


class Separator(nn.Module):
    def __init__(self, width, depth, head_size=128):
        super().__init__()
        self.proj = ops.Linear(768, width)
        self.memory_proj = ops.Linear(768, width)
        self.embed_anchors = nn.Module()
        self.embed_anchors.embed = ops.Embedding(4, 128)
        self.embed_anchors.gate = nn.Parameter(torch.empty(1))
        self.embed_anchors.proj = ops.Linear(128, width, bias=False)
        self.align_masked_video = nn.Module()
        self.align_masked_video.conv = ops.Conv1d(1024, width, 1)
        self.align_masked_video.layer_norm = ops.LayerNorm(width)
        self.align_masked_video.gate = nn.Parameter(torch.empty(1))
        self.transformer = Transformer(width, depth, head_size)
        with torch.device("cpu"):
            self.register_buffer(
                "freqs", torch.exp(-math.log(10000) * torch.arange(width // 2).float() / (width // 2)), persistent=False
            )

    def forward(self, noisy, time, audio, text, anchors):
        x = self.proj(torch.cat((noisy, torch.zeros_like(audio), audio), dim=2))
        # Text-only prompts still receive the projection bias of the zero visual input.
        video = self.align_masked_video
        blank = x.new_zeros(x.size(0), 1024, x.size(1))
        x = x + video.gate.to(x).tanh() * video.layer_norm(video.conv(blank).transpose(1, 2))
        anchor = self.embed_anchors
        x = x + anchor.gate.to(x).tanh() * anchor.proj(anchor.embed(anchors))
        angle = torch.outer(time.float(), self.freqs.to(time.device))
        memory = self.memory_proj(text) + torch.cat((angle.cos(), angle.sin()), dim=-1)[:, None].to(x)
        return self.transformer(x, time, memory)
