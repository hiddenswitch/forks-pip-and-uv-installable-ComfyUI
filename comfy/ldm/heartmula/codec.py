"""HeartCodec 48 kHz stereo scalar decoder and overlap reconstruction."""

import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm, utils
from ..audio.managed import managed
from ...ops import manual_cast as ops
from .flow import Flow

RATE = 48000
WINDOW = 372
HOP = 320
SAMPLES = 3840


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv1 = ops.Conv1d(width, width, 7, dilation=dilation)
        self.conv2 = ops.Conv1d(width, width, 1)
        self.activation1 = nn.PReLU()
        self.activation2 = nn.PReLU()

    def forward(self, x):
        y = self.activation1(self.conv1(F.pad(x, (6 * self.conv1.dilation[0], 0))))
        return x + self.activation2(self.conv2(y))


class Upsample(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.up_conv = nn.Module()
        self.up_conv.layer = ops.ConvTranspose1d(width * 2, width, stride * 2, stride)
        self.convs = nn.Sequential(*(Residual(width, d) for d in (1, 3, 5, 7, 9)))

    def forward(self, x):
        return self.convs(self.up_conv.layer(x)[..., : -self.up_conv.layer.stride[0]])


class Post(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = ops.Conv1d(64, 64, 7)
        self.activation = nn.PReLU()

    def forward(self, x):
        return self.activation(self.conv(F.pad(x.repeat_interleave(2, dim=-1), (6, 0))))


class ScalarDecoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            ops.Conv1d(128, 2048, 5, padding=2),
            *(Upsample(1024 >> i, s) for i, s in enumerate((5, 4, 4, 4, 3))),
            Post(),
            ops.Conv1d(64, 1, 7),
        )

    def forward(self, x):
        x = x.reshape(-1, 2, 128).permute(1, 2, 0)
        x = torch.round(9 * x) / 9
        for index, layer in enumerate(self):
            x = layer(F.pad(x, (6, 0)) if index == 7 else x)
        return x[:, 0]


class HeartCodec:
    def __init__(self, path):
        weights, metadata = utils.load_torch_file(path, return_metadata=True, safe_load=True)
        if (metadata or {}).get("heartcodec") != "20260123":
            raise ValueError("Expected converted HeartCodec 20260123 weights")
        with torch.device("meta"):
            flow = Flow()
            decoder = ScalarDecoder()
        self.flow = managed(flow, {k[5:]: v for k, v in weights.items() if k.startswith("flow.")})
        self.decoder = managed(decoder, {k[8:]: v for k, v in weights.items() if k.startswith("decoder.")})

    @torch.inference_mode()
    def decode(self, codes, seed, steps, guidance):
        if codes.ndim != 2 or codes.size(0) != 8 or not codes.size(1) or codes.min() < 0 or codes.max() >= 8192:
            raise ValueError("HeartCodec expects eight nonempty codebooks of 13-bit indices")
        length = codes.size(1)
        last = max(0, (length - WINDOW + HOP - 1) // HOP) * HOP
        windows = codes.repeat(1, (last + WINDOW + length - 1) // length)
        mm.load_models_gpu([self.flow])
        device = self.flow.load_device
        generator = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)
        frames = []
        prev = None
        progress = utils.ProgressBar(2 * (1 + last // HOP))
        for start in range(0, last + 1, HOP):
            noise = torch.randn(1, WINDOW * 2, 256, generator=generator, device=generator.device).to(device)
            latent = self.flow.model(windows[:, start : start + WINDOW].to(device), noise, prev, steps, guidance)
            prev = latent[:, HOP * 2 :]
            frames.append(latent.cpu())
            progress.update(1)
        # Reserve space for the full-rate stereo activations and convolution workspace.
        mm.load_models_gpu([self.decoder], memory_required=4 * 1024**3)
        output = torch.empty(2, (last + WINDOW) * SAMPLES)
        overlap = (WINDOW - HOP) * SAMPLES
        fade = torch.linspace(0, 1, overlap, dtype=torch.float64)
        for index, frame in enumerate(frames):
            mm.throw_exception_if_processing_interrupted()
            wave = self.decoder.model(frame.to(self.decoder.load_device)).cpu()
            start = index * HOP * SAMPLES
            if index:
                wave[:, :overlap] = output[:, start : start + overlap] * (1 - fade) + wave[:, :overlap] * fade
            output[:, start : start + wave.size(1)] = wave
            progress.update(1)
        return output[:, : length * SAMPLES].contiguous()
