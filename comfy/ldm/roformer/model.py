"""Stereo band-split and overlapping mel-band RoFormer inference."""

import torch
from torch import nn
from torch.nn import functional as F

from ...audio import MelScale
from ...ops import manual_cast as ops

RATE = 44100
FFT = 2048
HOP = 441
BS_BINS = (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width))

    def forward(self, x):
        return F.normalize(x, dim=-1) * (x.size(-1) ** 0.5) * self.gamma.to(x)


class Rotary(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.freqs = nn.Parameter(torch.empty(head_size // 2), requires_grad=False)

    def forward(self, q, k):
        phase = torch.outer(torch.arange(q.size(-2), device=q.device, dtype=q.dtype), self.freqs.to(q))
        phase = phase.repeat_interleave(2, dim=-1)
        cosine, sine = phase.cos(), phase.sin()

        def rotate(x):
            paired = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
            return x * cosine + paired * sine

        return rotate(q), rotate(k)


class Attention(nn.Module):
    def __init__(self, width, heads, head_size=64):
        super().__init__()
        self.norm = Norm(width)
        self.head_size = head_size
        self.rotary_embed = Rotary(head_size)
        self.to_qkv = ops.Linear(width, 3 * heads * head_size, bias=False)
        self.to_gates = ops.Linear(width, heads)
        self.to_out = nn.Sequential(ops.Linear(heads * head_size, width, bias=False))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = self.to_qkv(x).unflatten(-1, (3, -1, self.head_size)).permute(2, 0, 3, 1, 4)
        q, k = self.rotary_embed(q, k)
        result = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x).sigmoid().unsqueeze(-1)
        return self.to_out((result.transpose(1, 2) * gates).flatten(2))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            Norm(width),
            ops.Linear(width, 4 * width),
            nn.GELU(),
            nn.Identity(),
            ops.Linear(4 * width, width),
        )

    def forward(self, x):
        return self.net(x)


class Axis(nn.Module):
    def __init__(self, width, heads, mel):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(width, heads), FeedForward(width)])])
        self.norm = Norm(width) if mel else nn.Identity()

    def forward(self, x):
        seq = x.flatten(0, 1)
        for block in self.layers[0]:
            seq = seq + block(seq)
        return self.norm(seq).reshape(x.shape)


class Bands(nn.Module):
    def __init__(self, width, sizes):
        super().__init__()
        self.sizes = sizes
        self.to_features = nn.ModuleList(nn.Sequential(Norm(n), ops.Linear(n, width)) for n in sizes)

    def forward(self, x):
        pieces = x.split(self.sizes, dim=-1)
        return torch.stack([layer(piece) for layer, piece in zip(self.to_features, pieces)], dim=2)


class Mask(nn.Module):
    def __init__(self, width, sizes, mel):
        super().__init__()
        self.to_freqs = nn.ModuleList()
        hidden = width * 4
        for size in sizes:
            layers = [ops.Linear(width, hidden), nn.Tanh()]
            if mel:
                layers.extend([ops.Linear(hidden, hidden), nn.Tanh()])
            layers.append(ops.Linear(hidden, 2 * size))
            self.to_freqs.append(nn.Sequential(nn.Sequential(*layers), nn.GLU(dim=-1)))

    def forward(self, x):
        masks = [layer(band) for band, layer in zip(x.unbind(2), self.to_freqs)]
        return torch.view_as_complex(torch.cat(masks, dim=-1).unflatten(-1, (-1, 2))).transpose(1, 2)


class RoFormer(nn.Module):
    def __init__(self, mel, outputs, width=None, depth=None, heads=8):
        super().__init__()
        width = width or (384 if mel else 512)
        depth = depth or (6 if mel else 12)
        self.mel = mel
        bins = BS_BINS
        if mel:
            with torch.device("cpu"):
                bands = MelScale(60, RATE, 0, RATE // 2, FFT // 2 + 1).fb.T > 0
                bands[0, 0] = bands[-1, -1] = True
                bins = bands.sum(1).tolist()
                channel_bins = bands.repeat_interleave(2, dim=1)
                self.register_buffer(
                    "indices",
                    channel_bins.nonzero()[:, 1].contiguous(),
                    persistent=False,
                )
                self.register_buffer("counts", channel_bins.sum(0).float()[:, None], persistent=False)
        sizes = [4 * n for n in bins]
        self.band_split = Bands(width, sizes)
        self.layers = nn.ModuleList(nn.ModuleList(Axis(width, heads, mel) for _ in range(2)) for _ in range(depth))
        self.final_norm = nn.Identity() if mel else Norm(width)
        self.mask_estimators = nn.ModuleList(Mask(width, sizes, mel) for _ in range(outputs))

    def forward(self, audio):
        batch, channels, samples = audio.shape
        window = torch.hann_window(FFT, device=audio.device)
        spectrum = torch.stft(audio.flatten(0, 1), FFT, HOP, window=window, return_complex=True)
        spectrum = spectrum.unflatten(0, (batch, channels)).transpose(1, 2).flatten(1, 2)
        features = spectrum.index_select(1, self.indices.to(audio.device)) if self.mel else spectrum
        x = self.band_split(torch.view_as_real(features.transpose(1, 2)).flatten(2))
        for time_axis, frequency_axis in self.layers:
            x = frequency_axis(time_axis(x.transpose(1, 2)).transpose(1, 2))
        x = self.final_norm(x)
        masks = torch.stack([head(x) for head in self.mask_estimators], dim=1)
        if self.mel:
            combined = masks.new_zeros(batch, len(self.mask_estimators), *spectrum.shape[1:])
            combined.scatter_add_(2, self.indices.to(x.device)[:, None].expand_as(masks), masks)
            masks = combined / self.counts.to(x.device)
        masked = (spectrum[:, None] * masks).unflatten(2, (-1, channels)).transpose(2, 3).flatten(0, 2)
        masked[:, 0] = 0
        return torch.istft(masked, FFT, HOP, window=window, length=samples).reshape(batch, -1, channels, samples)
