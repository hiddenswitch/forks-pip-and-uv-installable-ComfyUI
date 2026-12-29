"""Two-pass offline time and pitch processing with the Rubber Band 3 C API."""

import ctypes as c
from ctypes.util import find_library
from functools import lru_cache

import numpy as np
import torch

from .. import audio, model_management as mm, utils
from .timeline import samples


@lru_cache(maxsize=1)
def library():
    path = find_library("rubberband")
    if not path:
        raise RuntimeError("Install Rubber Band Library 3 or newer for offline pitch and tempo processing.")
    lib = c.CDLL(path)
    state, size, scale = c.c_void_p, c.c_uint, c.c_double
    planes = c.POINTER(c.POINTER(c.c_float))
    index = c.POINTER(size)
    for name, result, args in [
        ("new", state, [size, size, c.c_int, scale, scale]),
        ("delete", None, [state]),
        ("set_formant_scale", None, [state, scale]),
        ("set_expected_input_duration", None, [state, size]),
        ("set_max_process_size", None, [state, size]),
        ("set_key_frame_map", None, [state, size, index, index]),
        ("study", None, [state, planes, size, c.c_int]),
        ("process", None, [state, planes, size, c.c_int]),
        ("available", c.c_int, [state]),
        ("retrieve", size, [state, planes, size]),
    ]:
        func = getattr(lib, "rubberband_" + name, None)
        if func is None:
            raise RuntimeError("Rubber Band 3 or newer is required")
        func.argtypes = args
        func.restype = result
    return lib


def pointers(block):
    ptr = c.POINTER(c.c_float)
    return (ptr * len(block))(*(channel.ctypes.data_as(ptr) for channel in block))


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
    lib = library()
    # R3, channels together, no worker threads, optional formant preservation.
    options = 0x20000000 | 0x10000000 | 0x00010000 | (0x01000000 if preserve else 0)
    chunk = 4096
    if target * wave.size(0) * wave.size(1) * 4 > mm.get_free_memory(torch.device("cpu")):
        raise ValueError("Insufficient memory for stretched audio")
    result = torch.zeros(*wave.shape[:-1], target)
    progress = utils.ProgressBar(2 * wave.size(0) * length)
    for source, dest in zip(wave.numpy(), result.numpy()):
        state = lib.rubberband_new(rate, len(source), options, ratio, 2 ** (pitch / 12))
        if not state:
            raise RuntimeError("Cannot create Rubber Band stretcher")
        try:
            lib.rubberband_set_expected_input_duration(state, length)
            lib.rubberband_set_max_process_size(state, chunk)
            if formants:
                lib.rubberband_set_formant_scale(state, 2 ** ((formants - (pitch if preserve else 0)) / 12))
            if anchors:
                indices = c.c_uint * len(anchors)
                lib.rubberband_set_key_frame_map(state, len(anchors), *(indices(*axis) for axis in zip(*anchors)))
            buffer = np.empty((len(source), chunk), np.float32)
            offset = 0
            for process in (lib.rubberband_study, lib.rubberband_process):
                for start in range(0, length, chunk):
                    mm.throw_exception_if_processing_interrupted()
                    block = source[:, start : start + chunk]
                    n = block.shape[-1]
                    process(state, pointers(block), n, int(start + n == length))
                    progress.update(n)
                    if process is lib.rubberband_study:
                        continue
                    while (available := lib.rubberband_available(state)) > 0:
                        count = lib.rubberband_retrieve(state, pointers(buffer), min(available, chunk))
                        if not count:
                            raise RuntimeError("Stretcher returned no samples")
                        take = min(target - offset, count)
                        dest[:, offset : offset + take] = buffer[:, :take]
                        offset += take
            if offset < target - 1:
                raise RuntimeError(f"Stretcher returned only {offset} of {target} frames")
        finally:
            lib.rubberband_delete(state)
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
