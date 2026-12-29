"""Inference for Meta DeFormer 12-source music separation (arXiv 2612.27220)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import disable_weight_init as ops

SOURCES = (
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
)
VARIANTS = {
    "deformer_s": ((4, 256, 512), 512, 6),
    "deformer_m": ((4, 256, 768), 768, 12),
    "deformer_paper": ((4, 240, 480, 960), 896, 6),
}
VARIANTS["deformer_paper_adv"] = VARIANTS["deformer_paper"]
# Frequency kernel, stride and temporal convolution depth per band.
BANDS = ((3, 1, 3), (4, 4, 2), (16, 16, 1))


class TemporalGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        inner = width // 4
        self.norm_in = ops.GroupNorm(1, width)
        self.expand = ops.Conv1d(width, inner * 2, 3, padding=1)
        self.depthwise = ops.Conv1d(inner, inner, 3, groups=inner, padding=1)
        self.norm_hidden = ops.GroupNorm(1, inner)
        self.project = ops.Conv1d(inner, width, 1)

    def forward(self, x):
        h = self.depthwise(F.glu(self.expand(self.norm_in(x)), dim=1))
        h = self.norm_hidden(h)
        return x + self.project(h * torch.sigmoid(h))


class Analysis(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.band_convs = nn.ModuleList()
        self.band_mixers = nn.ModuleList()
        for kernel, stride, depth in BANDS:
            self.band_convs.append(ops.Conv2d(inputs, width, (kernel, 1), stride=(stride, 1)))
            self.band_mixers.append(nn.Sequential(*(TemporalGate(width) for _ in range(depth))))
        self.merge = ops.Conv2d(width, width, 3, padding=1)

    def forward(self, x):
        f = x.size(2)
        sections = x.tensor_split((math.ceil(0.175 * f), math.ceil((0.175 + 0.392) * f)), dim=2)
        reduced = []
        for band, conv, mixer in zip(sections, self.band_convs, self.band_mixers):
            stride = conv.stride[0]
            pad = 2 if stride == 1 else -band.size(2) % stride
            h = conv(F.pad(band, (0, 0, pad // 2, pad - pad // 2)))
            rows = h.transpose(1, 2)
            mixed = mixer(rows.flatten(0, 1)).view_as(rows)
            reduced.append(F.gelu(mixed.transpose(1, 2)))
        skip = torch.cat(reduced, dim=2)
        sizes = [(a.size(2), b.size(2)) for a, b in zip(reduced, sections)]
        return self.merge(skip), (skip, sizes)


class Synthesis(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.band_convs = nn.ModuleList(ops.ConvTranspose2d(inputs, width, (k, 1), stride=(s, 1)) for k, s, _ in BANDS)

    def forward(self, x, sizes):
        parts = []
        offset = 0
        for conv, (count, target) in zip(self.band_convs, sizes):
            band = conv(x.narrow(2, offset, count))
            parts.append(band.narrow(2, (band.size(2) - target) // 2, target))
            offset += count
        return torch.cat(parts, dim=2)


class JointAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.head_dim = min((d for d in range(4, width + 1, 4) if width % d == 0), key=lambda d: abs(d - 64))
        self.heads = width // self.head_dim
        axis = self.head_dim // 2
        # Released checkpoints use CPU float32 frequencies before device transfer.
        inv = 1 / (10000.0 ** (torch.arange(0, axis, 2, device="cpu").float() / axis))
        self.register_buffer("inv_freq", inv, persistent=False)
        self.qkv = ops.Linear(width, width * 3)
        self.out = ops.Linear(width, width)
        self.q_scale = nn.Parameter(torch.empty(self.head_dim))
        self.k_scale = nn.Parameter(torch.empty(self.head_dim))

    def forward(self, x, stream_length):
        # Two rotary axes encode both the global index and the index within each stream.
        i = torch.arange(x.size(1), device=x.device)
        ids = torch.stack((i, i % stream_length), -1)
        angles = (ids[..., None].float() * self.inv_freq).flatten(1).repeat_interleave(2, dim=-1)
        cos, sin = angles.cos(), angles.sin()

        def rotate(t, scale):
            h = t.float()
            h = (h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)).to(t.dtype) * scale
            rotated = torch.stack((-h[..., 1::2], h[..., ::2]), -1).flatten(-2)
            return h * cos.to(h) + rotated * sin.to(h)

        q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, self.head_dim)).permute(2, 0, 3, 1, 4)
        # The reference autocasts mixed fp32 Q/K and BF16 V inside PyTorch SDPA.
        attended = F.scaled_dot_product_attention(rotate(q, self.q_scale), rotate(k, self.k_scale), v)
        return self.out(attended.transpose(1, 2).reshape_as(x))


# Maximum elements per group in the optional memory-saving path. The
# full-batch path preserves the GEMM shapes of the published model.
MAX_GROUP = 24_000_000


class AttentionResidual(nn.Module):
    low_memory = False

    def __init__(self, width):
        super().__init__()
        self.norm = ops.LayerNorm(width)
        self.attn = JointAttention(width)

    def forward(self, x, length):
        # Each independent batch row contains all instruments, so slicing rows
        # bounds Q/K/V allocations without truncating the attention context.
        rows = max(1, MAX_GROUP // (x.size(1) * x.size(2)))
        if not self.low_memory or x.size(0) <= rows:
            return x + self.attn(self.norm(x), length)
        return torch.cat([part + self.attn(self.norm(part), length) for part in x.split(rows)])


class MLPResidual(nn.Module):
    low_memory = False

    def __init__(self, width):
        super().__init__()
        self.norm = ops.LayerNorm(width)
        self.mlp = nn.Sequential(ops.Linear(width, 4 * width), nn.GELU(), ops.Linear(4 * width, width))

    def forward(self, x):
        if not self.low_memory or x.numel() <= MAX_GROUP:
            return x + self.mlp(self.norm(x))
        rows = x.flatten(0, -2)
        return torch.cat([part + self.mlp(self.norm(part)) for part in rows.split(MAX_GROUP // x.size(-1))]).view_as(x)


class AxialBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.time_attn = AttentionResidual(width)
        self.freq_attn = AttentionResidual(width)
        self.mlp = MLPResidual(width)

    def forward(self, x):
        b, k, f, t, c = x.shape
        rows = x.transpose(1, 2).reshape(b * f, k * t, c)
        h = self.time_attn(rows, t).reshape(b, f, k, t, c)
        columns = h.permute(0, 3, 2, 1, 4).reshape(b * t, k * f, c)
        h = self.freq_attn(columns, f).reshape(b, t, k, f, c)
        return self.mlp(h.permute(0, 2, 3, 1, 4))


class Demix(nn.Module):
    def __init__(self, channels, width, depth, slots):
        super().__init__()
        self.expand = ops.Linear(channels, slots * width)
        self.embed = nn.Parameter(torch.empty(slots, 1, 1, width))
        self.blocks = nn.Sequential(*(AxialBlock(width) for _ in range(depth)))
        self.contract = ops.Linear(width, channels)
        self.affine_scale = nn.Parameter(torch.empty(slots, 1, 1, channels))
        self.affine_shift = nn.Parameter(torch.empty_like(self.affine_scale))

    def forward(self, x):
        x = self.expand(x.movedim(1, -1)).unflatten(-1, (self.embed.size(0), -1))
        h = self.blocks(x.movedim(3, 1) + self.embed)
        return self.contract(h) * self.affine_scale + self.affine_shift


class Fusion(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = AttentionResidual(width)
        self.mlp = MLPResidual(width)
        self.proj = ops.Linear(2 * width, width)

    def forward(self, x, skip):
        b, c, f, t = x.shape
        h = torch.cat((x, skip), -1).movedim(1, -1).reshape(b * f, t * 2, c)
        h = self.mlp(self.attn(h, t))
        return self.proj(torch.cat(h.chunk(2, 1), -1)).reshape(b, f, t, c).movedim(-1, 1)


class DeFormer(nn.Module):
    def __init__(self, dims, width, depth, slots=len(SOURCES), nfft=4096, hop=1024, low_memory=False):
        super().__init__()
        self.nfft = nfft
        self.hop = hop
        self.encoder = nn.ModuleList(Analysis(a, b) for a, b in zip(dims, dims[1:]))
        self.bottleneck = Demix(dims[-1], width, depth, slots)
        self.fusions = nn.ModuleList(Fusion(d) for d in dims[:0:-1])
        self.upsamplers = nn.ModuleList(Synthesis(dims[i], dims[i - 1]) for i in range(len(dims) - 1, 1, -1))
        self.readouts = nn.ModuleList(Synthesis(dims[1], dims[0]) for _ in range(slots))

        for module in self.modules():
            if isinstance(module, (AttentionResidual, MLPResidual)):
                module.low_memory = low_memory

    def forward(self, mix, indices):
        batch, channels, length = mix.shape
        padded = (length // self.hop + 1) | 1
        window = torch.ones(self.nfft, device=mix.device)
        x = F.pad(mix.flatten(0, 1), (0, padded * self.hop - length))
        z = torch.stft(x, self.nfft, self.hop, window=window, normalized=True, return_complex=True)
        x = torch.view_as_real(z).movedim(-1, 1).reshape(batch, channels * 2, *z.shape[1:])
        levels = []
        for layer in self.encoder:
            x, level = layer(x)
            levels.append(level)
        slots = self.bottleneck(x)
        # Only fusion is memory intensive. Keep the reference batch layout for convolutions.
        decoded = [slots[:, i].movedim(-1, 1) for i in indices]
        for stage, (skip, sizes) in enumerate(reversed(levels)):
            fused = [self.fusions[stage](item, skip) for item in decoded]
            if stage < len(self.upsamplers):
                x = self.upsamplers[stage](torch.cat(fused), sizes)
                decoded = x.chunk(len(indices))
            else:
                x = torch.stack([self.readouts[i](item, sizes) for i, item in zip(indices, fused)], dim=1)
        spectrum = x.float().reshape(-1, 2, *x.shape[-2:]).movedim(1, -1).contiguous()
        wav = torch.istft(torch.view_as_complex(spectrum), self.nfft, self.hop, window=window, normalized=True)
        return wav[..., :length].reshape(batch, len(indices), channels, length)
