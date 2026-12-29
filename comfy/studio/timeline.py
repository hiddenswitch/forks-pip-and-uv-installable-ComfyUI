"""Sample-aligned stereo bus and clip automation."""

import json
import math
import re

import numpy as np
import torch

from .. import audio, model_management, utils


def position(value, unit, rate, bpm, meter):
    scale = {"samples": 1, "seconds": rate, "beats": 60 * rate / bpm, "bars": meter * 60 * rate / bpm}[unit]
    if not math.isfinite(value) or value < 0:
        raise ValueError("Timeline positions must be finite and nonnegative")
    return round(value * scale)


def samples(recording):
    x = recording["waveform"]
    if x.ndim != 3 or x.shape[1] not in (1, 2) or x.shape[-1] == 0 or x.shape[0] == 0:
        raise ValueError("Expected nonempty mono or stereo AUDIO")
    if not torch.isfinite(x).all():
        raise ValueError("Audio contains non-finite samples")
    return x.detach().float().cpu()


def automation(text, unit, rate, bpm, meter):
    config = json.loads(text or "{}")
    if not isinstance(config, dict) or set(config) - {"gain_db", "pan"}:
        raise ValueError("Use gain_db or pan arrays of [position, value] points")
    result = {}
    for name, points in config.items():
        data = []
        low, high = (-120, 36) if name == "gain_db" else (-1, 1)
        for timestamp, value in points:
            sample = position(timestamp, unit, rate, bpm, meter)
            if not low <= value <= high or (data and data[-1][0] >= sample):
                raise ValueError(f"Invalid {name} value or unordered sample positions")
            data.append((sample, value))
        if data:
            result[name] = data
    return result


def add_clip(timeline, recording, track, start, offset, duration, unit, gain_db, pan, fade_in, fade_out, points):
    if not re.fullmatch(r"[\w -]{1,80}", track) or not track.strip():
        raise ValueError("Track names may contain letters, numbers, spaces, dashes and underscores")
    rate, bpm, meter = (timeline[k] for k in ("rate", "bpm", "meter"))
    x = samples(recording)
    source_rate = recording["sample_rate"]
    skip = position(offset, unit, source_rate, bpm, meter)
    length = position(duration, unit, source_rate, bpm, meter) if duration else x.size(-1) - skip
    if skip >= x.shape[-1] or length <= 0:
        raise ValueError("The clip has no audio at that offset")
    x = audio.resample(x[..., skip : skip + length], source_rate, rate)
    clip = dict(
        track=track,
        wave=x,
        start=position(start, unit, rate, bpm, meter),
        gain_db=gain_db,
        pan=pan,
        fade_in=round(fade_in * rate / 1000),
        fade_out=round(fade_out * rate / 1000),
        automation=automation(points, unit, rate, bpm, meter),
    )
    return {**timeline, "clips": [*timeline["clips"], clip]}


def envelope(clip, length):
    def param(key):
        points = clip["automation"].get(key)
        if not points:
            return torch.tensor(clip[key], dtype=torch.float32)
        times, values = zip(*points)
        return torch.from_numpy(np.interp(np.arange(length), times, values)).float()

    level = torch.pow(10.0, param("gain_db") / 20)
    pan = param("pan")
    # Stereo balance preserves both channels exactly in the center.
    gain = torch.stack(((1 - pan).clamp_max(1), (1 + pan).clamp_max(1)))
    gain = gain.reshape(2, -1).expand(-1, length) * level
    for key in ("fade_in", "fade_out"):
        n = min(clip[key], length)
        if n:
            ramp = torch.linspace(0, 1, n)
            if key == "fade_in":
                gain[:, :n] *= ramp
            else:
                gain[:, -n:] *= ramp.flip(0)
    return gain


def render(timeline, stop=0, unit="seconds"):
    clips = timeline["clips"]
    if not clips:
        raise ValueError("Add at least one clip before rendering")
    rate = timeline["rate"]
    length = (
        position(stop, unit, rate, timeline["bpm"], timeline["meter"])
        if stop
        else max(c["start"] + c["wave"].shape[-1] for c in clips)
    )
    batch = max(c["wave"].size(0) for c in clips)
    if length < 1 or any(c["wave"].size(0) not in (1, batch) for c in clips):
        raise ValueError("Check render duration and input batch sizes")
    required = length * batch * 8 * (len({clip["track"] for clip in clips}) + 2)
    if required > model_management.get_free_memory(torch.device("cpu")):
        raise ValueError("Timeline tracks exceed available host memory. Shorten the render range.")
    tracks = {}
    progress = utils.ProgressBar(len(clips))
    for clip in clips:
        model_management.throw_exception_if_processing_interrupted()
        name = clip["track"]
        if name not in tracks:
            tracks[name] = torch.zeros(batch, 2, length)
        start = clip["start"]
        wave = clip["wave"]
        n = min(wave.shape[-1], length - start)
        if n > 0:
            tracks[name][..., start : start + n] += wave[..., :n] * envelope(clip, wave.shape[-1])[..., :n]
        progress.update(1)
    mix = sum(tracks.values())
    return {"sample_rate": rate, "waveform": mix}, (mix, rate, tracks)
