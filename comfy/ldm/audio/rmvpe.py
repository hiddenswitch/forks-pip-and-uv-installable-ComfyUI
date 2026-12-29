"""RMVPE vocal pitch and voicing at 10 ms intervals."""

import torch
from torch import nn
from torch.nn import functional as F

from ... import audio, model_management as mm, utils
from ...ops import manual_cast as ops
from .managed import managed


class Residual(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.shortcut = ops.Conv2d(inputs, width, 1) if inputs != width else nn.Identity()
        self.conv = nn.Sequential(
            ops.Conv2d(inputs, width, 3, padding=1, bias=False),
            ops.BatchNorm2d(width),
            nn.ReLU(),
            ops.Conv2d(width, width, 3, padding=1, bias=False),
            ops.BatchNorm2d(width),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


def blocks(inputs, width, depth):
    return nn.Sequential(Residual(inputs, width), *(Residual(width, width) for _ in range(depth - 1)))


class Down(nn.Module):
    def __init__(self, inputs, width, depth):
        super().__init__()
        self.conv = blocks(inputs, width, depth)


class Up(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.conv1 = nn.Sequential(
            ops.ConvTranspose2d(width * 2, width, 3, stride=2, padding=1, output_padding=1, bias=False),
            ops.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.conv2 = blocks(width * 2, width, depth)

    def forward(self, x, skip):
        return self.conv2(torch.cat((self.conv1(x), skip), dim=1))


class UNet(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.bn = ops.BatchNorm2d(1)
        self.encoder.layers = nn.ModuleList(Down(width << (i - 1) if i else 1, width << i, depth) for i in range(5))
        self.intermediate = nn.Module()
        self.intermediate.layers = nn.ModuleList(
            Down(width * 32 if i else width * 16, width * 32, depth) for i in range(4)
        )
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList(Up(width << i, depth) for i in reversed(range(5)))

    def forward(self, x):
        x = self.encoder.bn(x)
        skips = []
        for layer in self.encoder.layers:
            skip = layer.conv(x)
            skips.append(skip)
            x = F.avg_pool2d(skip, 2)
        for layer in self.intermediate.layers:
            x = layer.conv(x)
        for layer, skip in zip(self.decoder.layers, reversed(skips)):
            x = layer(x, skip)
        return x


class Recurrent(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gru = nn.GRU(384, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class Network(nn.Module):
    def __init__(self, width=16, depth=4, hidden=256):
        super().__init__()
        self.register_buffer("filters", torch.empty(128, 513))
        self.unet = UNet(width, depth)
        self.cnn = ops.Conv2d(width, 3, 3, padding=1)
        self.fc = nn.Sequential(Recurrent(hidden), ops.Linear(hidden * 2, 360), nn.Sigmoid())

    def features(self, wave):
        wave = F.pad(wave, (0, max(0, 513 - wave.size(-1))))
        window = torch.hann_window(1024).to(wave)
        spec = torch.stft(wave, 1024, 160, window=window, return_complex=True)
        magnitude = (spec.real.square() + spec.imag.square()).sqrt()
        return (self.filters @ magnitude).clamp_min(1e-5).log()

    def forward(self, mel):
        frames = mel.size(-1)
        x = F.pad(mel, (0, -frames % 32)).transpose(1, 2).unsqueeze(1)
        x = self.cnn(self.unet(x)).transpose(1, 2).flatten(2)
        return self.fc(x)[:, :frames]


def decode(scores, threshold):
    confidence, centers = scores.max(-1)
    weights = F.pad(scores, (4, 4)).unfold(-1, 9, 1)[torch.arange(len(scores)), centers].double()
    indices = centers[:, None] + torch.arange(-4, 5)
    cents = (weights * (indices.double() * 20 + 1997.3794084376191)).sum(1) / weights.sum(1).clamp_min(1e-12)
    hz = 10 * torch.exp2(cents / 1200)
    return hz.masked_fill(confidence <= threshold, 0).float(), confidence


class RMVPE:
    def __init__(self, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("rmvpe") != "16k":
            raise ValueError("Expected converted RMVPE weights")
        with torch.device("meta"):
            model = Network()
        self.patcher = managed(model, weights)

    @torch.inference_mode()
    def track(self, waveform, rate, threshold):
        if waveform.ndim != 3 or waveform.size(0) != 1 or not waveform.numel():
            raise ValueError("RMVPE expects one nonempty recording")
        wave = audio.resample(waveform.cpu().float().mean(1), rate, 16000)
        mm.load_models_gpu([self.patcher])
        model = self.patcher.model
        mel = model.features(wave.to(self.patcher.load_device))[..., : wave.size(-1) // 160 + 1]
        # Align window origins to the 32-frame pooling stride and retain context on both sides.
        length = mel.size(-1)
        progress = utils.ProgressBar((length + 4095) // 4096)
        frames = []
        for start in range(0, length, 4096):
            mm.throw_exception_if_processing_interrupted()
            left = max(0, start - 512)
            prediction = model(mel[..., left : start + 4096 + 512])[0]
            frames.append(prediction[start - left : start - left + 4096].cpu())
            progress.update(1)
        hz, confidence = decode(torch.cat(frames), threshold)
        return {
            "sample_rate": rate,
            "samples": waveform.size(-1),
            "positions": torch.arange(len(hz)) * rate // 100,
            "hz": hz,
            "confidence": confidence,
            "voiced": hz > 0,
        }
