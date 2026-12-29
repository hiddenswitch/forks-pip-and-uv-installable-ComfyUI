"""Stereo phase-locked time stretching and pitch shifting on a sample timeline."""

from fractions import Fraction

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from .. import audio, model_management as mm, utils
from .timeline import samples


def _vocoder(source, rate, positions, size, hop, envelope_shift, progress):
    window = np.hanning(size)
    bins = np.arange(size // 2 + 1)
    frequencies = bins * (2 * np.pi / size)
    padded = np.pad(source, ((0, 0), (size // 2, size // 2)))
    output = np.zeros((len(source), size + hop * (len(positions) - 1)), dtype=np.float32)
    weights = np.zeros(output.shape[-1], dtype=np.float32)
    phase = np.zeros_like(frequencies)
    previous = last_energy = None

    for i, pos in enumerate(positions):
        if not i % 64:
            mm.throw_exception_if_processing_interrupted()
            progress.update(min(64, len(positions) - i))
        spectrum = np.fft.rfft(padded[:, pos : pos + size] * window)
        energy = np.linalg.norm(spectrum, axis=0)
        if previous is not None:
            # Track the inter-frame phase shared by both channels. Preserve the
            # phase within each peak's region and reset on sharp attacks.
            delta = pos - positions[i - 1]
            if delta:
                cross = (spectrum * previous.conj()).sum(0)
                residual = np.angle(cross * np.exp(-1j * frequencies * delta))
                speed = frequencies + residual / delta
            phase += speed * (hop - delta)
            peaks = np.flatnonzero((energy[1:-1] > energy[:-2]) & (energy[1:-1] >= energy[2:])) + 1
            if len(peaks):
                boundaries = (peaks[:-1] + peaks[1:]) // 2
                phase = phase[peaks[np.searchsorted(boundaries, bins)]]
            if np.maximum(energy - last_energy, 0).sum() > 0.55 * energy.sum():
                phase.fill(0)
        else:
            speed = frequencies
        last_energy, previous = energy, spectrum
        if envelope_shift != 1:
            envelope = gaussian_filter1d(np.log(energy + 1e-7), 100 * size / rate)
            correction = np.interp(bins / envelope_shift, bins, envelope) - envelope
            spectrum = spectrum * np.exp(np.clip(correction, -3, 3))
        frame = np.fft.irfft(spectrum * np.exp(1j * phase))
        region = slice(i * hop, i * hop + size)
        output[:, region] += frame * window
        weights[region] += window**2
    return output / weights.clip(min=1e-6)


def stretch(recording, ratio, pitch, preserve, formants, anchors=()):
    if ratio == 1 and not pitch and not formants and not anchors:
        return recording
    rate = recording["sample_rate"]
    wave = samples(recording).contiguous()
    length = wave.shape[-1]
    target = round(length * ratio)
    if (
        not 8000 <= rate <= 192000
        or not 0.125 <= ratio <= 8
        or not 1 <= target < 2**32
        or length >= 2**32
        or not -36 <= pitch <= 36
        or not -24 <= formants <= 24
    ):
        raise ValueError("Check stretch ratio, pitch range, sample rate and duration")
    previous = (0, 0)
    for a, b in anchors:
        if not previous[0] < a < length or not previous[1] < b < target:
            raise ValueError("Alignment markers must increase and fall inside both clips")
        previous = a, b
    factor = Fraction(2 ** (pitch / 12)).limit_denominator(2048)
    scale = float(factor)
    envelope = 2 ** (formants / 12) / (scale if preserve else 1)
    size = 2 ** round(np.log2(rate * 0.046))
    hop = size // 8
    frames = round(target * scale)
    # The vocoder holds padded input, overlap sums and weights for one batch item.
    workspace = (length + 2 * frames + target) * wave.size(1) + frames
    if 4 * (workspace + target * wave.size(0) * wave.size(1)) > mm.get_free_memory(torch.device("cpu")):
        raise ValueError("Insufficient memory for stretched audio")
    if not frames:
        raise ValueError("Clip too short for requested pitch")
    points = np.array([(0, 0), *anchors, (length, target)])
    times = np.arange(0, frames + hop, hop) / scale
    positions = np.rint(np.interp(times, points[:, 1], points[:, 0])).astype(np.int64)
    progress = utils.ProgressBar(len(positions) * len(wave))
    result = torch.empty(*wave.shape[:-1], target)
    for source, dest in zip(wave.numpy(), result.numpy()):
        stretched = _vocoder(source, rate, positions, size, hop, envelope, progress)
        samples_out = stretched[:, size // 2 : size // 2 + frames]
        if factor != 1:
            samples_out = resample_poly(
                samples_out, factor.denominator, factor.numerator, axis=-1, window=("kaiser", 10)
            )
        count = min(target, samples_out.shape[-1])
        dest[:, :count] = samples_out[:, :count]
        dest[:, count:] = 0
    return {"waveform": result, "sample_rate": rate}


def align(recording, source, destination, transpose, preserve):
    sr = source["sample_rate"]
    dr = destination["sample_rate"]
    if recording["sample_rate"] != sr or recording["waveform"].shape[-1] != source["samples"]:
        raise ValueError("Source grid must match the clip")
    if transpose:
        if source.get("root") is None or destination.get("root") is None:
            raise ValueError("Connect analyzed grids with identifiable keys or disable transposition")

        def major_root(grid):
            return grid["root"] + (3 if grid["key"].endswith(" minor") else 0)

        shift = (major_root(destination) - major_root(source) + 6) % 12 - 6
    else:
        shift = 0

    def markers(grid):
        beats = grid["beats"]
        if grid["downbeats"]:
            beats = beats[beats.index(grid["downbeats"][0]) :]
        if len(beats) < 3:
            raise ValueError("At least three beat markers are required")
        return beats

    src = markers(source)
    dst = markers(destination)
    count = min(len(src), len(dst))
    segment = recording["waveform"][..., src[0] : src[count - 1]]
    start = round(dst[0] * sr / dr)
    end = round(dst[count - 1] * sr / dr)
    anchors = [(a - src[0], round(b * sr / dr) - start) for a, b in zip(src[1 : count - 1], dst[1 : count - 1])]
    result = stretch(
        {"waveform": segment, "sample_rate": sr}, (end - start) / segment.shape[-1], shift, preserve, 0, anchors
    )
    wave = audio.resample(result["waveform"], sr, dr, lowpass_filter_width=64)
    remaining = destination["samples"] - dst[0]
    result = torch.nn.functional.pad(wave[..., :remaining], (dst[0], max(0, remaining - wave.size(-1))))
    return {"sample_rate": dr, "waveform": result}, shift
