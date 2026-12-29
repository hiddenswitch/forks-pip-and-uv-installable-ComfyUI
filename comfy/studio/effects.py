"""Floating point mix inserts. All effects preserve sample positions."""

import math

from scipy import signal
import torch

from .. import audio, model_management as mm
from .master import dynamics
from .timeline import samples


def equalize(recording, frequency, gain, q):
    rate = recording["sample_rate"]
    if frequency >= rate / 2:
        raise ValueError("EQ center frequency must be below Nyquist")
    if not gain:
        return recording
    w = 2 * math.pi * frequency / rate
    a = 10 ** (gain / 40)
    alpha = math.sin(w) / (2 * q)
    mid = -2 * math.cos(w)
    # Keep floating point headroom through the entire chain.
    result = signal.lfilter(
        [1 + alpha * a, mid, 1 - alpha * a], [1 + alpha / a, mid, 1 - alpha / a], samples(recording).numpy(), axis=-1
    )
    return {"waveform": torch.from_numpy(result).float(), "sample_rate": rate}


def dynamics_insert(recording, sidechain, mode, threshold, ratio, attack, release, makeup):
    rate = recording["sample_rate"]
    wave = samples(recording)
    if sidechain is None:
        key = wave
    else:
        key = audio.resample(samples(sidechain), sidechain["sample_rate"], rate)
        if key.size(0) not in (1, wave.size(0)):
            raise ValueError("Use a single sidechain or matching batch sizes")
        key = torch.nn.functional.pad(key, (0, wave.size(-1) - key.size(-1))).expand(wave.size(0), -1, -1)
    output = []
    for x, guide in zip(wave.numpy(), key.numpy()):
        mm.throw_exception_if_processing_interrupted()
        result = dynamics(x, guide, rate, mode, threshold, ratio, attack, release, makeup)
        output.append(torch.from_numpy(result).float())
    return {"waveform": torch.stack(output), "sample_rate": rate}


def space(recording, effect, mix, delay_ms, feedback, decay, drive, width, impulse=None):
    dry = samples(recording)
    rate = recording["sample_rate"]
    if not mix:
        return recording
    if effect == "stereo width":
        mid = dry.mean(1, keepdim=True)
        wet = mid + (dry - mid) * width
    elif effect == "saturation":
        amount = 10 ** (drive / 20)
        wet = torch.tanh(dry * amount) / math.tanh(amount)
    elif effect == "delay":
        step = max(1, round(delay_ms * 0.001 * rate))
        wet = torch.zeros_like(dry)
        weight = 1.0
        for i in range(step, dry.size(-1), step):
            mm.throw_exception_if_processing_interrupted()
            wet[..., i:].add_(dry[..., :-i], alpha=weight)
            weight *= feedback
            if abs(weight) < 1e-5:
                break
    else:
        if impulse is not None:
            ir = audio.resample(samples(impulse), impulse["sample_rate"], rate)
            if ir.size(0) != 1:
                raise ValueError("Use one impulse response")
        else:
            size = round(rate * decay)
            time = torch.arange(size) / rate
            noise = torch.randn(1, 2, size, generator=torch.Generator().manual_seed(42))
            ir = noise * torch.exp(-6.907755 * time / decay)
            ir = ir / ir.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        wet = torch.from_numpy(signal.oaconvolve(dry.numpy(), ir.numpy(), axes=-1)[..., : dry.size(-1)]).float()
    return {"waveform": torch.lerp(dry, wet, mix), "sample_rate": rate}
