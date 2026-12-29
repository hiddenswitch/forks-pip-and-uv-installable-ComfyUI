"""Sample-based stereo playback for local SoundFont banks."""

from collections import defaultdict
from functools import lru_cache, partial
from itertools import chain
import io
import struct

import numpy as np
import soundfile as sf
from scipy.signal import lfilter


def chunks(data):
    offset = 0
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("Truncated SoundFont chunk")
        name, size = struct.unpack_from("<4sI", data, offset)
        offset += 8
        if offset + size > len(data):
            raise ValueError("Invalid SoundFont chunk size")
        yield name, data[offset : offset + size]
        offset += size + (size & 1)


class Bank:
    def __init__(self, path):
        with open(path, "rb") as stream:
            if stream.read(4) != b"RIFF":
                raise ValueError("Expected a RIFF SoundFont")
            stream.seek(8)
            if stream.read(4) != b"sfbk":
                raise ValueError("Expected a SoundFont bank")
            parts = {}
            for name, body in chunks(memoryview(stream.read())):
                if name == b"LIST":
                    parts.update(chunks(body[4:]))
        self.data = parts[b"smpl"]
        self.samples = list(struct.iter_unpack("<20s5IBbHH", parts[b"shdr"]))[:-1]
        self.regions = defaultdict(list)
        presets = list(struct.iter_unpack("<20sHHH12x", parts[b"phdr"]))
        instruments = list(struct.iter_unpack("<20sH", parts[b"inst"]))

        def groups(prefix, headers, terminal):
            bags = list(struct.iter_unpack("<HH", parts[prefix + b"bag"]))
            generators = list(struct.iter_unpack("<Hh", parts[prefix + b"gen"]))
            for start, stop in zip(headers, headers[1:]):
                shared = {}
                zones = []
                for i in range(start, stop):
                    zone = dict(generators[bags[i][0] : bags[i + 1][0]])
                    if terminal not in zone:
                        shared = zone
                    else:
                        zones.append(shared | zone)
                yield zones

        patches = list(groups(b"i", [x[1] for x in instruments], 53))
        for (_, program, bank, _), zones in zip(presets, groups(b"p", [x[3] for x in presets], 41)):
            for preset in zones:
                for zone in patches[preset[41] & 65535]:
                    self.regions[bank, program].append((preset, zone))

        self.decode = lru_cache(maxsize=128)(partial(self._sample, self.samples, self.data))

    @staticmethod
    def _sample(samples, buffer, index):
        _, start, end, left, right, rate, root, correction, _, flags = samples[index]
        if flags & 0x8000 or not 0 < rate <= 384000:
            raise ValueError("Unsupported SoundFont sample")
        if flags & 16:
            data, _ = sf.read(io.BytesIO(buffer[start:end]), dtype="float32")
        else:
            data = np.frombuffer(buffer[start * 2 : end * 2], dtype="<i2").astype(np.float32) / 32768
            left -= start
            right -= start
        if data.ndim != 1 or len(data) < 2:
            raise ValueError("Invalid SoundFont sample")
        return data, left, right, rate, root, correction

    def voices(self, bank, program, pitch, velocity):
        regions = self.regions.get((bank, program)) or self.regions.get((bank, 0)) or self.regions[0, program]
        for preset, zone in regions:
            if all(
                (g & 255) <= value <= ((g >> 8) & 255)
                for layer in (preset, zone)
                for op, value in ((43, pitch), (44, velocity))
                for g in [layer.get(op, 0x7F00)]
            ):
                yield preset, zone


def performances(events, stop):
    # Record changes once per channel. Sustain defers release until pedal-up.
    patch = defaultdict(int)
    bank = defaultdict(int)
    held = defaultdict(bool)
    sounding = defaultdict(list)
    changes = defaultdict(list)
    for pos, kind, ch, *values in chain(
        events, ((stop, "control_change", ch, 120, 0) for ch in {event[2] for event in events})
    ):
        if kind == "program_change":
            patch[ch] = values[0]
        elif kind == "note_on":
            sounding[ch].append([pos, 128 if ch % 16 == 9 else bank[ch], patch[ch], *values, False])
        elif kind == "pitchwheel":
            changes[ch].append((pos, "pitch", (values[0] - 8192) / 4096))
        elif kind in ("control_change", "note_off"):
            cc, value = values if kind == "control_change" else (None, None)
            if cc == 0:
                bank[ch] = value
            elif cc in (7, 10, 11):
                changes[ch].append((pos, {7: "volume", 10: "pan", 11: "expression"}[cc], value))
            elif cc == 64:
                held[ch] = value >= 64
            for note in sounding[ch][:]:
                if kind == "note_off" and note[3] == values[0] and not note[-1]:
                    note[-1] = True
                    if held[ch]:
                        break
                elif cc not in (120, 123) and not (cc == 64 and not held[ch] and note[-1]):
                    continue
                sounding[ch].remove(note)
                yield (*note[:-1], pos, changes[ch])
                if kind == "note_off":
                    break


def _seconds(timecents):
    return 0 if timecents <= -32768 else 2 ** (min(timecents, 8000) / 1200)


def play(bank, performance, wave, rate, gain):
    start, number, program, pitch, velocity, stop, changes = performance
    for preset, zone in bank.voices(number, program, pitch, velocity):

        def param(key, default=0, zone=zone, preset=preset):
            return zone.get(key, default) + preset.get(key, 0)

        data, left, right, sr, root, correction = bank.decode(zone[53] & 65535)
        root = zone.get(58, root)
        cents = (pitch - root) * param(56, 100) + 100 * param(51) + param(52) + correction
        left += param(2) + 32768 * param(45)
        right += param(3) + 32768 * param(50)
        mode = zone.get(54, 0) & 3
        delay, attack, hold, decay, release = [_seconds(param(k, -12000)) for k in (33, 34, 35, 36, 38)]
        sustain = np.clip(param(37), 0, 1440)
        first = start + round(delay * rate)
        end = min(len(wave[0]), stop + round(release * rate))
        if end <= first or first >= stop:
            continue
        state = dict(volume=100, expression=127, pan=64, pitch=0)
        cursor = param(0) + 32768 * param(4)
        limit = min(len(data), len(data) + param(1) + 32768 * param(12))
        loop = mode in (1, 3) and 0 <= left < right <= limit
        cutoff = 8.176 * 2 ** (min(param(8, 13500), 13500) / 1200)
        pole = np.exp(-2 * np.pi * cutoff / rate)
        history = [0.0]
        boundaries = [(pos, key, value) for pos, key, value in changes if pos < end]
        boundaries.extend([(stop, None, 0), (end, None, 0)])
        for boundary, key, value in sorted(boundaries, key=lambda x: x[0]):
            while first < boundary:
                n = min(boundary - first, 16384)
                step = sr / rate * 2 ** (np.clip(cents + state["pitch"] * 100, -14400, 14400) / 1200)
                at = cursor + np.arange(n) * step
                cursor += n * step
                if loop and (mode == 1 or first < stop):
                    mask = at >= right
                    at[mask] = left + (at[mask] - left) % (right - left)
                    if cursor >= right:
                        cursor = left + (cursor - left) % (right - left)
                idx = at.astype(np.int64)
                valid = (at >= 0) & (at < limit)
                idx = idx.clip(0, len(data) - 2)
                fraction = at - idx
                block = np.where(valid, data[idx] + fraction * (data[idx + 1] - data[idx]), 0)
                block, history = lfilter([1 - pole], [1, -pole], block, zi=history)
                t = (np.arange(n) + first - start) / rate - delay
                on = np.minimum(t, (stop - start) / rate - delay)
                ramp = np.clip(on / max(attack, 1 / rate), 0, 1)
                attenuation = sustain * np.clip((on - attack - hold) / max(decay, 1 / rate), 0, 1)
                attenuation += 960 * np.maximum(t - on, 0) / max(release, 1 / rate)
                level = gain * (velocity / 127 * state["volume"] / 127 * state["expression"] / 127) ** 2
                block *= level * ramp * 10 ** (-(attenuation + max(0, param(48)) * 0.4) / 200)
                pan = np.clip(param(17) / 500 + (state["pan"] - 64) / 64, -1, 1)
                wave[:, first : first + n] += np.sqrt([[1 - pan], [1 + pan]]) * block
                first += n
                if cursor >= limit and not loop:
                    first = end
            if key:
                state[key] = value
