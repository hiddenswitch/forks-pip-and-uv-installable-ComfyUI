"""Beat-synchronous pitch-class analysis and recurrent phrase labels."""

import numpy as np
from scipy import signal

from .. import audio, model_management as mm
from .timeline import samples

NAMES = "C Db D Eb E F Gb G Ab A Bb B".split()
RATE = 11025
SIZE = 4096


def features(wave, edges):
    freqs = np.fft.rfftfreq(SIZE, 1 / RATE)
    valid = (freqs >= 48) & (freqs < 2100)
    notes = 69 + 12 * np.log2(freqs[valid] / 440)
    bank = np.maximum(0, 1 - abs((notes[:, None] - np.arange(12) + 6) % 12 - 6))
    result = np.zeros((len(edges) - 1, 12))
    win = signal.windows.hann(SIZE)
    padded = np.pad(wave, SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::512]
    for i in range(0, len(frames), 256):
        mm.throw_exception_if_processing_interrupted()
        spec = np.abs(np.fft.rfft(frames[i : i + 256] * win))[:, valid]
        peaks = np.where((spec > np.roll(spec, 1, axis=1)) & (spec > np.roll(spec, -1, axis=1)), spec, 0)
        chroma = peaks**0.65 @ bank
        idx = np.searchsorted(edges, 512 * (i + np.arange(len(spec))), side="right") - 1
        np.add.at(result, idx.clip(0, len(result) - 1), chroma)
    return result / np.linalg.norm(result, axis=1, keepdims=True).clip(1e-8)


def templates(weights):
    return np.array([np.roll(w, k) for w in weights for k in range(12)])


def identify(x):
    major = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
    minor = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    profiles = templates([major, minor])
    profiles -= profiles.mean(1, keepdims=True)
    mean = x.mean(axis=0)
    mean -= mean.mean()
    scores = profiles @ mean / (np.linalg.norm(profiles, axis=1) * np.linalg.norm(mean)).clip(1e-9)
    best = int(scores.argmax())
    root = best % 12 if scores[best] > 0.25 else None
    name = NAMES[root] + (" minor" if best >= 12 else " major") if root is not None else "unknown"
    return dict(key=name, root=root, key_correlation=float(scores[best]))


def chords(x):
    triads = templates([np.isin(np.arange(12), chord) for chord in ([0, 4, 7], [0, 3, 7])])
    similarity = x @ triads.T / np.sqrt(3)
    scores = np.column_stack([similarity, np.full(len(x), 0.58)])
    back = []
    costs = scores[0]
    for row in scores[1:]:
        transitions = costs[:, None] + np.eye(25) * 0.09
        back.append(transitions.argmax(axis=0))
        costs = row + transitions.max(axis=0)
    path = [int(costs.argmax())]
    for prev in reversed(back):
        path.append(prev[path[-1]])
    return ["N" if j == 24 else NAMES[j % 12] + ("m" if j >= 12 else "") for j in reversed(path)]


def regions(labels, edges):
    spans = []
    for label, start, end in zip(labels, edges, edges[1:]):
        if spans and spans[-1]["label"] == label:
            spans[-1]["end"] = end
        else:
            spans.append(dict(label=label, start=start, end=end))
    return spans


def analyze(recording, grid, bars):
    rate = recording["sample_rate"]
    wave = samples(recording)
    length = wave.size(-1)
    if wave.size(0) != 1 or grid["sample_rate"] != rate or grid["samples"] != length:
        raise ValueError("Use one song and its matching beat grid")
    mono = audio.resample(wave.mean(1), rate, RATE)[0].numpy()
    beats = sorted({0, length, *grid["beats"]})
    x = features(mono, np.rint(np.array(beats) * RATE / rate))
    boundaries = sorted({0, length, *grid["downbeats"][::bars]})
    representatives = []
    labels = []
    for start, end in zip(boundaries, boundaries[1:]):
        a, b = np.searchsorted(beats, [start, end])
        group = x[a : max(a + 1, b)]
        pattern = group[np.linspace(0, len(group) - 1, 16).round().astype(int)].ravel()
        pattern /= max(1e-8, np.linalg.norm(pattern))
        match = [pattern @ other for other in representatives]
        if match and max(match) > 0.88:
            idx = int(np.argmax(match))
        else:
            idx = len(representatives)
            representatives.append(pattern)
        labels.append(f"P{idx + 1}")
    return {**grid, **identify(x), "chords": regions(chords(x), beats), "sections": regions(labels, boundaries)}
