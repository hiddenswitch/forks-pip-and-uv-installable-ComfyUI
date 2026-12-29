"""Hybrid Transformer Demucs with parallel waveform and spectrogram paths."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops


class Gain(nn.Module):
    def __init__(self, channels, last=False):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(channels))
        self.last = last

    def forward(self, x):
        gain = self.scale.to(x)
        return x * (gain if self.last else gain[:, None])


class DConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = channels // 8
        self.layers = nn.ModuleList(
            nn.Sequential(
                ops.Conv1d(channels, hidden, 3, padding=d, dilation=d),
                ops.GroupNorm(1, hidden),
                nn.GELU(),
                ops.Conv1d(hidden, 2 * channels, 1),
                ops.GroupNorm(1, 2 * channels),
                nn.GLU(1),
                Gain(channels),
            )
            for d in (1, 2)
        )

    def forward(self, x):
        shape = x.shape
        if len(shape) == 4:
            x = x.transpose(1, 2).flatten(0, 1)
        for layer in self.layers:
            x = x + layer(x)
        if len(shape) == 4:
            x = x.unflatten(0, (shape[0], shape[2])).transpose(1, 2)
        return x


class Encoder(nn.Module):
    def __init__(self, inputs, width, spectral):
        super().__init__()
        self.conv = (
            ops.Conv2d(inputs, width, (8, 1), (4, 1), (2, 0)) if spectral else ops.Conv1d(inputs, width, 8, 4, 2)
        )
        self.dconv = DConv(width)
        self.rewrite = (ops.Conv2d if spectral else ops.Conv1d)(width, width * 2, 1)

    def forward(self, x):
        if x.ndim == 3 and x.size(-1) % 4:
            x = F.pad(x, (0, -x.size(-1) % 4))
        return F.glu(self.rewrite(self.dconv(F.gelu(self.conv(x)))), dim=1)


class Decoder(nn.Module):
    def __init__(self, width, outputs, spectral, last):
        super().__init__()
        self.last = last
        self.rewrite = (ops.Conv2d if spectral else ops.Conv1d)(width, 2 * width, 3, padding=1)
        self.dconv = DConv(width)
        self.conv_tr = (
            ops.ConvTranspose2d(width, outputs, (8, 1), (4, 1))
            if spectral
            else ops.ConvTranspose1d(width, outputs, 8, 4)
        )

    def forward(self, x, skip, length):
        x = self.conv_tr(self.dconv(F.glu(self.rewrite(x + skip), dim=1)))
        x = x[:, :, 2:-2, :] if x.ndim == 4 else x[..., 2 : length + 2]
        return x if self.last else F.gelu(x)


class Attention(nn.Module):
    def __init__(self, width, cross):
        super().__init__()
        if cross:
            self.query = ops.Linear(width, width)
            self.kv = ops.Linear(width, width * 2)
        else:
            self.in_proj = ops.Linear(width, width * 3)
        self.out_proj = ops.Linear(width, width)

    def forward(self, x, context):
        if context is None:
            q, k, v = self.in_proj(x).chunk(3, -1)
        else:
            q = self.query(x)
            k, v = self.kv(context).chunk(2, -1)
        q, k, v = [t.unflatten(-1, (8, -1)).transpose(1, 2) for t in (q, k, v)]
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(y.transpose(1, 2).flatten(2))


class TransformerLayer(nn.Module):
    def __init__(self, width, cross):
        super().__init__()
        self.cross = cross
        if cross:
            self.cross_attn = Attention(width, cross)
            self.norm3 = ops.LayerNorm(width)
        else:
            self.self_attn = Attention(width, cross)
        self.norm1 = ops.LayerNorm(width)
        self.norm2 = ops.LayerNorm(width)
        self.linear1 = ops.Linear(width, 4 * width)
        self.linear2 = ops.Linear(4 * width, width)
        self.gamma_1 = Gain(width, True)
        self.gamma_2 = Gain(width, True)
        self.norm_out = ops.GroupNorm(1, width)

    def forward(self, x, other):
        if self.cross:
            update = self.cross_attn(self.norm1(x), self.norm2(other))
        else:
            update = self.self_attn(self.norm1(x), None)
        x = x + self.gamma_1(update)
        hidden = self.norm3(x) if self.cross else self.norm2(x)
        x = x + self.gamma_2(self.linear2(F.gelu(self.linear1(hidden))))
        return self.norm_out(x.transpose(1, 2)).transpose(1, 2)


def positions(frames, bins, width, device):
    # The training implementation builds the two-dimensional positions on the CPU.
    scale = torch.exp(torch.arange(0.0, width // 2, 2, device="cpu") * (-math.log(10000) / (width // 2)))

    def axis(n):
        angle = torch.arange(n, device="cpu")[:, None] * scale
        return torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(1)

    return (
        torch.cat((axis(frames)[:, None].expand(-1, bins, -1), axis(bins)[None].expand(frames, -1, -1)), dim=-1)
        .flatten(0, 1)
        .to(device)
    )


class Fusion(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.norm_in = ops.LayerNorm(width)
        self.norm_in_t = ops.LayerNorm(width)
        self.layers = nn.ModuleList(TransformerLayer(width, i % 2) for i in range(depth))
        self.layers_t = nn.ModuleList(TransformerLayer(width, i % 2) for i in range(depth))

    def forward(self, spec, wave):
        _, width, bins, frames = spec.shape
        spec = self.norm_in(spec.transpose(1, 3).flatten(1, 2)) + positions(frames, bins, width, spec.device)
        half = width // 2
        angle = torch.arange(wave.size(-1), device=wave.device)[:, None] / (
            10000 ** (torch.arange(half, device=wave.device) / (half - 1))
        )
        wave = self.norm_in_t(wave.transpose(1, 2)) + torch.cat((angle.cos(), angle.sin()), -1)
        for a, b in zip(self.layers, self.layers_t):
            spec, wave = a(spec, wave), b(wave, spec)
        return spec.unflatten(1, (frames, bins)).transpose(1, 3), wave.transpose(1, 2)


def normalize(x):
    dims = tuple(range(1, x.ndim))
    mean, std = x.mean(dims, keepdim=True), x.std(dims, keepdim=True)
    return (x - mean) / (std + 1e-5), mean[:, None], std[:, None]


class HTDemucs(nn.Module):
    def __init__(self, sources, base=48, width=512, depth=5):
        super().__init__()
        self.sources = sources
        if sources == 6:
            width = base * 8
        self.freq_emb = nn.Module()
        self.freq_emb.embedding = ops.Embedding(512, base)
        for spectral, prefix, channels in ((True, "", 4), (False, "t", 2)):
            levels = [channels, base, base * 2, base * 4, base * 8]
            enc = nn.ModuleList(Encoder(a, b, spectral) for a, b in zip(levels, levels[1:]))
            levels[0] *= sources
            dec = nn.ModuleList(Decoder(levels[i + 1], levels[i], spectral, i == 0) for i in reversed(range(4)))
            setattr(self, prefix + "encoder", enc)
            setattr(self, prefix + "decoder", dec)
        self.channel_upsampler = ops.Conv1d(base * 8, width, 1) if width != base * 8 else nn.Identity()
        self.channel_upsampler_t = ops.Conv1d(base * 8, width, 1) if width != base * 8 else nn.Identity()
        self.channel_downsampler = ops.Conv1d(width, base * 8, 1) if width != base * 8 else nn.Identity()
        self.channel_downsampler_t = ops.Conv1d(width, base * 8, 1) if width != base * 8 else nn.Identity()
        self.crosstransformer = Fusion(width, depth)

    def forward(self, audio):
        batch, _, length = audio.shape
        frames = math.ceil(length / 1024)
        padded = F.pad(audio, (1536, 1536 + frames * 1024 - length), mode="reflect")
        window = torch.hann_window(4096, device="cpu").to(audio)
        z = torch.stft(padded.flatten(0, 1), 4096, 1024, window=window, normalized=True, return_complex=True)[
            :, :-1, 2:-2
        ]
        features = torch.view_as_real(z).movedim(-1, 1).reshape(batch, 4, 2048, frames)
        spec, sm, ss = normalize(features)
        wave, wm, ws = normalize(audio)
        skips = []
        for i, (a, b) in enumerate(zip(self.encoder, self.tencoder)):
            size = wave.size(-1)
            spec, wave = a(spec), b(wave)
            if i == 0:
                emb = self.freq_emb.embedding(torch.arange(spec.size(2), device=spec.device))
                spec = spec + 0.2 * (emb * 10).T[None, :, :, None]
            skips.append((spec, wave, size))
        spec = self.channel_upsampler(spec.flatten(2)).unflatten(2, (-1, frames))
        spec, wave = self.crosstransformer(spec, self.channel_upsampler_t(wave))
        spec = self.channel_downsampler(spec.flatten(2)).unflatten(2, (-1, frames))
        wave = self.channel_downsampler_t(wave)
        for a, b in zip(self.decoder, self.tdecoder):
            s, w, size = skips.pop()
            spec, wave = a(spec, s, frames), b(wave, w, size)
        spec = spec.unflatten(1, (self.sources, 4)) * ss + sm
        z = torch.view_as_complex(spec.reshape(-1, 2, 2048, frames).movedim(1, -1).contiguous())
        z = F.pad(z, (2, 2, 0, 1))
        decoded = torch.istft(z, 4096, 1024, window=window, normalized=True, length=frames * 1024 + 3072)
        wave = wave.unflatten(1, (self.sources, 2)) * ws + wm
        return wave + decoded[:, 1536 : 1536 + length].reshape_as(wave)
