"""ROSVOT frame encoding, relative-position Conformer and note pooling."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops


class ChannelNorm(ops.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


def conv(width, inputs=None):
    return ops.Conv1d(inputs or width, width, 3, padding=1)


class Scale(nn.Module):
    def forward(self, x):
        return x * (3**-0.5)


class Residual(nn.Module):
    def __init__(self, width, count=1):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(ChannelNorm(width), conv(width), Scale(), nn.LeakyReLU(), ops.Conv1d(width, width, 1))
            for _ in range(count)
        )

    def forward(self, x):
        mask = x.abs().sum(1, keepdim=True) > 0
        for block in self.blocks:
            x = (x + block(x)) * mask
        return x


class Stack(nn.Module):
    def __init__(self, width, count=1):
        super().__init__()
        self.res_blocks = nn.Sequential(Residual(width, count))
        self.last_norm = ChannelNorm(width)
        self.post_net1 = conv(width)

    def forward(self, x):
        x = x.transpose(1, 2)
        mask = x.abs().sum(1, keepdim=True) > 0
        x = self.last_norm(self.res_blocks(x)) * mask
        return (self.post_net1(x) * mask).transpose(1, 2)


class RelativeAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pos_bias_u = nn.Parameter(torch.empty(4, width // 4))
        self.pos_bias_v = nn.Parameter(torch.empty(4, width // 4))
        self.linear_q = ops.Linear(width, width)
        self.linear_k = ops.Linear(width, width)
        self.linear_v = ops.Linear(width, width)
        self.linear_out = ops.Linear(width, width)
        self.linear_pos = ops.Linear(width, width, bias=False)

    def forward(self, x, position, mask):
        def split(y):
            return y.unflatten(-1, (4, -1)).transpose(1, 2)

        q = split(self.linear_q(x))
        content = (q + self.pos_bias_u[:, None]) @ split(self.linear_k(x)).transpose(-1, -2)
        offset = (q + self.pos_bias_v[:, None]) @ split(self.linear_pos(position)).transpose(-1, -2)
        length = x.size(1)
        shifted = F.pad(offset, (1, 0)).reshape(-1, length + 1, length)[:, 1:].reshape_as(offset)
        weights = (content + shifted) / math.sqrt(q.size(-1))
        weights = weights.masked_fill(~mask[:, None, None, :], -torch.inf).softmax(-1)
        out = weights @ split(self.linear_v(x))
        return self.linear_out(out.transpose(1, 2).flatten(2))


class Convolution(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pointwise_conv1 = ops.Conv1d(width, width * 2, 1)
        self.depthwise_conv = ops.Conv1d(width, width, 9, groups=width, padding=4)
        self.norm = nn.BatchNorm1d(width)
        self.pointwise_conv2 = ops.Conv1d(width, width, 1)

    def forward(self, x):
        y = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        y = self.norm(self.depthwise_conv(y))
        return self.pointwise_conv2(y * y.sigmoid()).transpose(1, 2)


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.w_1 = ops.Conv1d(width, width * 4, 1)
        self.w_2 = ops.Conv1d(width * 4, width, 1)

    def forward(self, x):
        return self.w_2(self.w_1(x.transpose(1, 2)).relu()).transpose(1, 2)


class Layer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm_ff_macaron = ops.LayerNorm(width)
        self.feed_forward_macaron = FeedForward(width)
        self.norm_mha = ops.LayerNorm(width)
        self.self_attn = RelativeAttention(width)
        self.norm_conv = ops.LayerNorm(width)
        self.conv_module = Convolution(width)
        self.norm_ff = ops.LayerNorm(width)
        self.feed_forward = FeedForward(width)
        self.norm_final = ops.LayerNorm(width)

    def forward(self, x, position, mask):
        x = x + 0.5 * self.feed_forward_macaron(self.norm_ff_macaron(x))
        x = x + self.self_attn(self.norm_mha(x), position, mask)
        x = x + self.conv_module(self.norm_conv(x))
        return self.norm_final(x + 0.5 * self.feed_forward(self.norm_ff(x)))


class Middle(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pre = conv(width)
        self.post = conv(width)
        self.net = nn.Module()
        self.net.encoder_layers = nn.ModuleList(Layer(width) for _ in range(2))
        self.net.layer_norm = ops.LayerNorm(width)

    def forward(self, x):
        x = self.pre(x).transpose(1, 2)
        mask = x.abs().sum(-1) > 0
        width = x.size(2)
        # The trained encoder uses the leading slice of a reversed 5,000-position table.
        freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
        phase = (4999 - torch.arange(x.size(1), dtype=torch.float32))[:, None] * freq
        position = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[None].to(x)
        x = x * math.sqrt(width)
        for layer in self.net.encoder_layers:
            x = layer(x, position, mask)
        return self.post((self.net.layer_norm(x) * mask[..., None]).transpose(1, 2))


class UNet(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.down = nn.Module()
        self.down.layers = nn.ModuleList(
            nn.Sequential(Residual(width), conv(width), Residual(width)) for _ in range(depth)
        )
        self.mid = Middle(width)
        self.up = nn.Module()
        self.up.ups = nn.ModuleList(
            nn.Sequential(ops.ConvTranspose1d(width, width, 3, 2, 1, 1), ChannelNorm(width, eps=1e-6), nn.LeakyReLU())
            for _ in range(depth)
        )
        self.up.layers = nn.ModuleList(nn.Sequential(conv(width, 2 * width), Residual(width)) for _ in range(depth))
        for stage in (self.down, self.up):
            stage.last_norm = ChannelNorm(width, eps=1e-6)
            stage.post_net = conv(width)

    def forward(self, x):
        x = x.transpose(1, 2)
        skips = []
        for layer in self.down.layers:
            skips.append(layer(x))
            x = F.avg_pool1d(skips[-1], 2)
        x = self.mid(self.down.post_net(self.down.last_norm(x)))
        for up, layer, skip in zip(self.up.ups, self.up.layers, reversed(skips)):
            x = layer(torch.cat((up(x), skip), dim=1))
        return self.up.post_net(self.up.last_norm(x)).transpose(1, 2)


class PitchDecoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.multihead_dot_attn = ops.Linear(width, 4)
        self.post = Stack(width)
        self.pitch_out = ops.Linear(width, 89)

    def forward(self, x, boundaries):
        weights = self.multihead_dot_attn(x).sigmoid()
        features = (x.unsqueeze(-1) * weights.unsqueeze(-2)).mean(-1)
        index = boundaries.cumsum(1).unsqueeze(-1)
        count = int(index.max()) + 1
        denom = x.new_zeros(1, count, 1).scatter_add_(1, index, weights.mean(-1, keepdim=True))
        sums = x.new_zeros(1, count, x.size(-1)).scatter_add_(1, index.expand_as(features), features)
        pitch = self.pitch_out(self.post(sums / (denom + 1e-5))).argmax(-1)
        return pitch.masked_fill((pitch < 30) | (pitch > 85), 0)


class Predictor(nn.Module):
    def __init__(self, words, width=256):
        super().__init__()
        self.mel_proj = conv(width, 40)
        self.mel_encoder = Stack(width, 2)
        self.pitch_embed = ops.Embedding(300, width)
        self.uv_embed = ops.Embedding(3, width)
        self.cond_encoder = Stack(width)
        self.net = UNet(width, 3 if words else 4)
        if words:
            self.word_bd_out = ops.Linear(width, 1)
        else:
            self.word_bd_embed = ops.Embedding(3, width)
            self.note_bd_out = ops.Linear(width, 1)
            self.pitch_decoder = PitchDecoder(width)

    def forward(self, mel, pitch, uv, word_bd=None):
        x = self.mel_encoder(self.mel_proj(mel.transpose(1, 2)).transpose(1, 2))
        x = x + (self.pitch_embed(pitch) + self.uv_embed(uv))
        if word_bd is not None:
            x = x + self.word_bd_embed(word_bd)
        features = self.net(self.cond_encoder(x))
        head = self.word_bd_out if word_bd is None else self.note_bd_out
        return (head(features).squeeze(-1) / 0.2).clamp(-16, 16), features
