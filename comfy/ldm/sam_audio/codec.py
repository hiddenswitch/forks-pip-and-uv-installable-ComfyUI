"""48 kHz DACVAE analysis and synthesis including the learned watermark branch."""

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops

HOP = 1920
RATE = 48000


class Snake(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.alpha = nn.Parameter(torch.empty(1, width, 1))

    def forward(self, x):
        a = self.alpha.to(x)
        return x + (a + 1e-9).reciprocal() * torch.sin(x * a).square()


class CausalConv(ops.Conv1d):
    def forward(self, x):
        stride = self.stride[0]
        return super().forward(F.pad(x, (self.kernel_size[0] - stride, -x.size(-1) % stride)))


class Residual(nn.Module):
    def __init__(self, width, dilation=1, causal=False):
        super().__init__()
        if causal:
            self.block = nn.Sequential(
                nn.ELU(), CausalConv(width, width // 2, 3), nn.ELU(), ops.Conv1d(width // 2, width, 1)
            )
        else:
            self.block = nn.Sequential(
                Snake(width),
                ops.Conv1d(width, width, 7, dilation=dilation, padding=3 * dilation),
                Snake(width),
                ops.Conv1d(width, width, 1),
            )

    def forward(self, x):
        return x + self.block(x)


class Down(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.block = nn.Sequential(
            *(Residual(width, d) for d in (1, 3, 9)),
            Snake(width),
            ops.Conv1d(width, width * 2, stride * 2, stride, padding=stride // 2),
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, width, stride, mark_stride):
        super().__init__()
        self.mark_stride = mark_stride
        small = width // 3
        self.block = nn.ModuleList(
            [
                Snake(width * 2),
                ops.ConvTranspose1d(width * 2, width, stride * 2, stride, padding=stride // 2),
                nn.ELU(),
                ops.ConvTranspose1d(small * 2, small, mark_stride * 2, mark_stride),
                Residual(width, 1),
                Residual(width, 3),
                Residual(small, causal=True),
                Residual(small, causal=True),
                Residual(width, 9),
                nn.Identity(),
                nn.ELU(),
                CausalConv(small, small * 2, mark_stride * 2, mark_stride),
            ]
        )

    def forward(self, x):
        for i in (0, 1, 4, 5, 8):
            x = self.block[i](x)
        return x

    def analyze_mark(self, x):
        for i in (7, 10, 11):
            x = self.block[i](x)
        return x

    def synthesize_mark(self, x):
        x = self.block[3](self.block[2](x))[..., : -self.mark_stride]
        return self.block[6](x)


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(512, 512, 2)

    def forward(self, x):
        y, _ = self.lstm(x.permute(2, 0, 1))
        return x + y.permute(1, 2, 0)


class Watermark(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_block = nn.Module()
        self.encoder_block.pre = nn.Sequential(
            Snake(96), ops.Conv1d(96, 1, 7, padding=3), nn.Tanh(), CausalConv(1, 32, 7)
        )
        self.encoder_block.post = nn.Sequential(Recurrent(), nn.ELU(), CausalConv(512, 128, 7))
        self.msg_processor = nn.Module()
        self.msg_processor.msg_processor = ops.Embedding(32, 128)
        self.decoder_block = nn.Module()
        self.decoder_block.pre = nn.Sequential(CausalConv(128, 512, 7), Recurrent())
        self.decoder_block.post = nn.Sequential(nn.ELU(), CausalConv(32, 1, 7))

    def forward(self, x, stages, message):
        signal = self.encoder_block.pre[:3](x)
        mark = self.encoder_block.pre[3](signal)
        for stage in reversed(stages):
            mark = stage.analyze_mark(mark)
        mark = self.encoder_block.post(mark)
        indices = 2 * torch.arange(16, device=x.device) + message.to(x.device)
        mark = mark + self.msg_processor.msg_processor(indices.long()).sum(1).unsqueeze(-1)
        mark = self.decoder_block.pre(mark)
        for stage in stages:
            mark = stage.synthesize_mark(mark)
        return signal + 0.25 * self.decoder_block.post(mark)


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.block = nn.Sequential(
            ops.Conv1d(1, 64, 7, padding=3),
            *(Down(64 * 2**i, stride) for i, stride in enumerate((2, 8, 10, 12))),
            Snake(1024),
            ops.Conv1d(1024, 1024, 3, padding=1),
        )
        self.quantizer = nn.Module()
        self.quantizer.in_proj = ops.Conv1d(1024, 256, 1)
        self.quantizer.out_proj = ops.Conv1d(128, 1024, 1)
        self.decoder = nn.Module()
        self.decoder.model = nn.Sequential(
            ops.Conv1d(1024, 1536, 7, padding=3),
            *(Up(768 // 2**i, s, m) for i, (s, m) in enumerate(zip((12, 10, 8, 2), (8, 5, 4, 2)))),
        )
        self.decoder.wm_model = Watermark()

    def encode(self, x):
        pad = -x.size(-1) % HOP
        if pad:
            x = F.pad(x, (0, pad), mode="reflect" if pad < x.size(-1) else "replicate")
        return self.quantizer.in_proj(self.encoder.block(x)).chunk(2, dim=1)[0]

    def decode(self, x, message):
        features = self.decoder.model(self.quantizer.out_proj(x))
        return self.decoder.wm_model(features, self.decoder.model[1:], message)
