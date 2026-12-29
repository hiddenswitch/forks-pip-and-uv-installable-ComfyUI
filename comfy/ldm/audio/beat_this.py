"""Beat This! frame prediction and beat-aligned downbeat decoding."""

from bisect import bisect_left
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from ... import audio, model_management, utils
from ...model_patcher import get_model_patcher_class
from ...ops import manual_cast as ops
from ..roformer.model import Attention, FeedForward, Norm

RATE = 22050
FPS = 50
BORDER = 6
CONTEXT = 1500 - 2 * BORDER


class Partial(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attnF = Attention(width, width // 32, 32)
        self.ffF = FeedForward(width)
        self.attnT = Attention(width, width // 32, 32)
        self.ffT = FeedForward(width)

    def forward(self, x):
        batch, _, bins, frames = x.shape
        y = x.transpose(1, 3).flatten(0, 1)
        y = y + self.attnF(y)
        y = y + self.ffF(y)
        y = y.unflatten(0, (batch, frames)).transpose(1, 2).flatten(0, 1)
        y = y + self.attnT(y)
        y = y + self.ffT(y)
        return y.unflatten(0, (batch, bins)).permute(0, 3, 1, 2)


class FrontBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.partial = Partial(width)
        self.conv2d = ops.Conv2d(width, width * 2, (2, 3), (2, 1), (0, 1), bias=False)
        self.norm = ops.BatchNorm2d(width * 2)

    def forward(self, x):
        return F.gelu(self.norm(self.conv2d(self.partial(x))))


class Frontend(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.stem = nn.Module()
        # A singleton spatial axis lets the managed operation stage parameters and running statistics together.
        self.stem.bn1d = ops.BatchNorm2d(128)
        self.stem.conv2d = ops.Conv2d(1, 32, (4, 3), (4, 1), (0, 1), bias=False)
        self.stem.bn2d = ops.BatchNorm2d(32)
        self.blocks = nn.Sequential(*(FrontBlock(n) for n in (32, 64, 128)))
        self.linear = ops.Linear(1024, width)

    def forward(self, x):
        y = self.stem.bn1d(x.transpose(1, 2).unsqueeze(2)).transpose(1, 2)
        y = F.gelu(self.stem.bn2d(self.stem.conv2d(y)))
        return self.linear(self.blocks(y).flatten(1, 2).transpose(1, 2))


class BeatThis(nn.Module):
    def __init__(self, width=512, depth=6):
        super().__init__()
        self.frontend = Frontend(width)
        self.transformer_blocks = nn.Module()
        self.transformer_blocks.layers = nn.ModuleList(
            nn.ModuleList([Attention(width, width // 32, 32), FeedForward(width)]) for _ in range(depth)
        )
        self.transformer_blocks.norm = Norm(width)
        self.task_heads = nn.Module()
        self.task_heads.beat_downbeat_lin = ops.Linear(width, 2)

    def forward(self, x):
        x = self.frontend(x)
        for attn, ffn in self.transformer_blocks.layers:
            x = x + attn(x)
            x = x + ffn(x)
        y = self.task_heads.beat_downbeat_lin(self.transformer_blocks.norm(x))
        beat, downbeat = y.float().unbind(-1)
        return torch.stack((beat + downbeat, downbeat), dim=1)


def log_mel(mono):
    window = torch.hann_window(1024, device=mono.device)
    z = torch.stft(mono, 1024, 441, window=window, normalized=True, return_complex=True)
    bank = audio.MelScale(128, RATE, 30, 11000, 513, area_normalize=False).to(mono.device)
    return torch.log1p(1000 * bank(z.abs()).T)


def peak_frames(row):
    indices = torch.nonzero((row > 0) & (row == F.max_pool1d(row[None], 7, 1, 3)[0])).flatten().tolist()
    merged = []
    for frame in indices:
        if merged and frame - merged[-1] <= 1:
            merged[-1] = (frame + merged[-1]) / 2
        else:
            merged.append(frame)
    return merged


def grid(logits, rate, samples):
    beats, downbeats = map(peak_frames, logits)

    def positions(frames):
        return [round(frame * rate / FPS) for frame in frames if round(frame * rate / FPS) < samples]

    beats = positions(beats)
    downbeats = positions(downbeats)

    def nearest(mark):
        right = bisect_left(beats, mark)
        if right and (right == len(beats) or mark - beats[right - 1] <= beats[right] - mark):
            return right - 1
        return right

    bar_indices = sorted({nearest(mark) for mark in downbeats}) if beats else []
    bars = [beats[i] for i in bar_indices]
    intervals = [b - a for a, b in zip(beats, beats[1:]) if b > a]
    meter = [b - a for a, b in zip(bar_indices, bar_indices[1:])]
    return {
        "sample_rate": rate,
        "samples": samples,
        "beats": beats,
        "downbeats": bars,
        "bpm": 60 * rate / statistics.median(intervals) if intervals else 0.0,
        "beats_per_bar": statistics.mode(meter) if meter else 0,
    }


class BeatTracker:
    def __init__(self, model):
        model.eval().requires_grad_(False)
        self.patcher = get_model_patcher_class()(
            model,
            load_device=model_management.get_torch_device(),
            offload_device=model_management.unet_offload_device(),
        )
        model_management.archive_model_dtypes(model)

    @classmethod
    def load(cls, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("beat_this") not in ("final0", "final1", "final2"):
            raise ValueError("Expected converted Beat This! weights")
        with torch.device("meta"):
            model = BeatThis()
        model.load_state_dict(weights, strict=True, assign=True)
        return cls(model)

    @torch.inference_mode()
    def predict(self, mono):
        model_management.load_models_gpu([self.patcher])
        spec = log_mel(mono.to(self.patcher.load_device))
        total = spec.size(0)
        padded = F.pad(spec, (0, 0, BORDER, BORDER))
        predictions = spec.new_empty(2, total)
        starts = list(range(0, total, CONTEXT))
        starts[-1] = max(0, total - CONTEXT)
        progress = utils.ProgressBar(len(starts))
        # The earlier window wins where the last full window overlaps its predecessor.
        for start in reversed(starts):
            model_management.throw_exception_if_processing_interrupted()
            clip = padded[start : start + CONTEXT + 2 * BORDER]
            predictions[:, start : start + CONTEXT] = self.patcher.model(clip[None])[0, :, BORDER:-BORDER]
            progress.update(1)
        return predictions.cpu()
