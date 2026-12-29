"""Apollo restoration for lossy music, operating on each channel independently."""

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops

FFT = 882
BANDS = (5,) * 79 + (FFT // 2 + 1 - 79 * 5,)


class ChannelNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))

    def forward(self, x):
        norm = x.float().square().mean(1, keepdim=True).add(1e-5).rsqrt()
        return (x * norm).to(x.dtype) * self.weight.to(x)[:, None]


class BandAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input_norm = ChannelNorm(width)
        self.weight = ops.Conv1d(width, width * 3, 1, bias=False)
        self.output = ops.Conv1d(width, width, 1, bias=False)
        self.MLP = nn.Sequential(ChannelNorm(width), ops.Conv1d(width, width * 8, 1, bias=False), nn.SiLU())
        self.MLP_output = ops.Conv1d(width * 4, width, 1, bias=False)
        self.register_buffer("cos_freq", torch.empty(100, width // 8))
        self.register_buffer("sin_freq", torch.empty(100, width // 8))

    def rotate(self, x):
        paired = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)
        size = x.size(-2)
        return (x * self.cos_freq[:size].to(x) + paired * self.sin_freq[:size].to(x)).contiguous()

    def forward(self, x):
        packed = self.weight(self.input_norm(x)).unflatten(1, (8, -1)).transpose(2, 3)
        q, k, v = packed.chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v.contiguous())
        x = x + self.output(attended.transpose(2, 3).flatten(1, 2))
        gate, value = self.MLP(x).chunk(2, dim=1)
        return x + self.MLP_output(F.silu(gate) * value)


class TemporalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(
            ops.Conv1d(width, width, 7, padding=3, groups=width),
            ChannelNorm(width),
            ops.Conv1d(width, 4 * width, 1),
            nn.SiLU(),
            ops.Conv1d(4 * width, width, 1),
        )

    def forward(self, x):
        return x + self.conv(x)


class BandBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.band_net = BandAttention(width)
        self.seq_net = nn.Module()
        self.seq_net.blocks = nn.Sequential(*(TemporalBlock(width) for _ in range(3)))

    def forward(self, x):
        batch, bands, _, frames = x.shape
        y = self.band_net(x.transpose(1, 3).flatten(0, 1))
        y = y.unflatten(0, (batch, frames)).transpose(1, 3)
        return self.seq_net.blocks(y.flatten(0, 1)).unflatten(0, (batch, bands))


class Apollo(nn.Module):
    def __init__(self, width=256, depth=6):
        super().__init__()
        self.BN = nn.ModuleList(nn.Sequential(ChannelNorm(2 * n + 1), ops.Conv1d(2 * n + 1, width, 1)) for n in BANDS)
        self.net = nn.Sequential(*(BandBlock(width) for _ in range(depth)))
        self.output = nn.ModuleList(
            nn.Sequential(ChannelNorm(width), ops.Conv1d(width, 4 * n, 1), nn.GLU(1)) for n in BANDS
        )

    def forward(self, audio):
        window = torch.hann_window(FFT, device="cpu").to(audio)
        z = torch.stft(audio.flatten(0, 1), FFT, FFT // 2, window=window, return_complex=True)
        features = []
        for band, layer in zip(z.split(BANDS, dim=1), self.BN):
            power = (band.abs().square().sum(dim=1, keepdim=True) + torch.finfo(torch.float32).eps).sqrt()
            features.append(layer(torch.cat((band.real / power, band.imag / power, power.log()), dim=1)))
        hidden = self.net(torch.stack(features, dim=1))
        estimates = []
        for band, layer in zip(hidden.unbind(1), self.output):
            real, imag = layer(band).chunk(2, dim=1)
            estimates.append(torch.complex(real, imag))
        return torch.istft(torch.cat(estimates, dim=1), FFT, FFT // 2, window=window, length=audio.size(-1)).reshape_as(
            audio
        )
