"""Mono/stereo gated loudness, oversampled peak measurement and linked dynamics."""

import math
import numpy as np
from scipy import ndimage, signal
import torch

from .. import model_management as mm
from .timeline import samples


def k_filter(rate):
    if rate < 8000:
        raise ValueError("Loudness metering requires at least 8 kHz")
    sections = []
    for freq, q in ((1681.974450955532, 0.7071752369554193), (38.13547087613982, 0.5003270373253953)):
        k = math.tan(math.pi * freq / rate)
        norm = 1 + k / q + k * k
        if not sections:
            high = 10 ** (3.99984385397 / 20)
            slope = high**0.499666774155 * k / q
            b = [(high + slope + k * k) / norm, 2 * (k * k - high) / norm, (high - slope + k * k) / norm]
        else:
            b = [1, -2, 1]
        sections.append([*b, 1, 2 * (k * k - 1) / norm, (1 - k / q + k * k) / norm])
    return np.array(sections)


def integrated(wave, rate):
    weighted = signal.sosfilt(k_filter(rate), wave)
    block = round(0.4 * rate)
    hop = round(0.1 * rate)
    power = np.square(weighted).sum(0)
    if len(power) < block:
        power = np.pad(power, (0, block - len(power)))
    integral = np.concatenate(([0.0], np.cumsum(power)))
    energies = (integral[block::hop] - integral[:-block:hop]) / block
    absolute = energies[energies >= 10 ** ((-70 + 0.691) / 10)]
    if not len(absolute):
        return None
    return float(-0.691 + 10 * np.log10(absolute[absolute >= absolute.mean() * 0.1].mean()))


def true_envelope(wave):
    out = np.empty(wave.shape[-1], dtype=np.float64)
    # Include filter context across chunks so memory use stays bounded for long songs.
    for start in range(0, len(out), 262144):
        mm.throw_exception_if_processing_interrupted()
        end = min(start + 262144, len(out))
        left = max(0, start - 32)
        segment = wave[:, left : end + 32].astype(np.float64, copy=False)
        up = signal.resample_poly(segment, 4, 1, axis=-1, window=("kaiser", 8.6))
        phases = up[:, 4 * (start - left) : 4 * (end - left)].reshape(wave.shape[0], -1, 4)
        out[start:end] = np.abs(phases).max(axis=(0, 2))
    return np.maximum(out, np.abs(wave).max(axis=0))


def db(amplitude):
    return float(20 * np.log10(amplitude)) if amplitude > 0 else None


def meter(wave, rate):
    rms = np.sqrt(np.mean(np.square(wave, dtype=np.float64)))
    peak = np.abs(wave).max()
    return dict(
        lufs=integrated(wave, rate),
        true_peak_dbtp=db(true_envelope(wave).max()),
        peak_dbfs=db(peak),
        rms_dbfs=db(rms),
        crest_db=db(peak / rms) if rms else None,
        over_samples=int((np.abs(wave) > 1).sum()),
    )


def smooth(x, seconds, rate):
    if not seconds:
        return x
    a = math.exp(-1 / (seconds * rate))
    return signal.lfilter([1 - a], [1, -a], x, zi=[a * x[0]])[0]


def dynamics(wave, key, rate, mode, threshold, ratio, attack, release, makeup):
    level = np.abs(key).max(axis=0)
    level = ndimage.maximum_filter1d(level, max(1, round(rate * 0.005)))
    excess = 20 * np.log10(level.clip(1e-9)) - threshold
    if mode == "gate":
        reduction = np.maximum(-excess, 0) * (ratio - 1)
    else:
        reduction = np.maximum(excess, 0) * (1 - 1 / ratio)
    fast = smooth(reduction, attack * 0.001, rate)
    slow = smooth(fast, release * 0.001, rate)
    gain = np.minimum(fast, slow) if mode == "gate" else np.maximum(fast, slow)
    return wave * 10 ** ((makeup - gain) / 20)


def limit(wave, rate, ceiling, release):
    cap = 10 ** ((ceiling - 0.15) / 20)
    env = true_envelope(wave)
    if env.max() <= cap:
        return wave
    radius = max(1, round(0.005 * rate))
    peak = ndimage.maximum_filter1d(env, 2 * radius + 1)
    required = np.minimum(1, cap / peak.clip(1e-12))
    gain = ndimage.uniform_filter1d(required, radius)
    gain = np.minimum(gain, smooth(gain, release * 0.001, rate))
    rendered = wave * gain
    return rendered * min(1, cap / true_envelope(rendered).max())


def master(recording, mode, target, ceiling, release):
    wave = samples(recording)
    rate = recording["sample_rate"]
    outputs = []
    reports = []
    for track in wave.numpy():
        before = meter(track, rate)
        if mode == "measure":
            after = before
            rendered = track
        else:
            gain = 0 if before["lufs"] is None or mode == "limit" else target - before["lufs"]
            if mode == "normalize" and before["true_peak_dbtp"] is not None:
                gain = min(gain, ceiling - 0.15 - before["true_peak_dbtp"])
            rendered = track.astype(np.float64) * 10 ** (gain / 20)
            if mode in ("limit", "normalize and limit"):
                rendered = limit(rendered, rate, ceiling, release)
            rendered = rendered.astype(np.float32)
            after = meter(rendered, rate)
        reports.append(dict(before=before, after=after))
        outputs.append(torch.from_numpy(rendered))
    return {"waveform": torch.stack(outputs), "sample_rate": rate}, reports
