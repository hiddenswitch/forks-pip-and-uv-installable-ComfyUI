"""Standard MIDI File import and offline, floating point SoundFont playback."""

from collections import defaultdict, deque
import io
import struct

import torch

from . import model_management as mm, utils
from .midi import encode_midi


def _read_vlq(stream):
    value = 0
    for _ in range(4):
        byte = stream.read(1)
        if not byte:
            raise ValueError("Truncated MIDI delta or length")
        value = (value << 7) | (byte[0] & 127)
        if byte[0] < 128:
            return value
    raise ValueError("MIDI quantity exceeds four bytes")


def _track_events(data, index):
    stream = io.BytesIO(data)
    tick = port = running = 0
    kinds = ("note_off", "note_on", "polytouch", "control_change", "program_change", "aftertouch", "pitchwheel")
    while stream.tell() < len(data):
        tick += _read_vlq(stream)
        status = stream.read(1)
        if not status:
            raise ValueError("Missing MIDI status")
        code = status[0]
        if code < 128:
            if not running:
                raise ValueError("Missing MIDI running status")
            code = running
            stream.seek(-1, 1)
        if code in (0xFF, 0xF0, 0xF7):
            meta = stream.read(1) if code == 0xFF else None
            length = _read_vlq(stream)
            value = stream.read(length)
            if len(value) != length:
                raise ValueError("Truncated MIDI payload")
            if meta == b"\x2f":
                break
            if meta == b"\x21":
                if length != 1:
                    raise ValueError("Invalid MIDI port")
                port = value[0]
            if meta == b"\x51":
                if length != 3:
                    raise ValueError("Invalid MIDI tempo")
                yield tick, index, 0, "tempo", [int.from_bytes(value, "big")]
            if meta is None:
                running = 0
            continue
        if code >= 0xF0:
            raise ValueError("Unsupported MIDI system message")
        running = code
        kind = kinds[(code >> 4) - 8]
        size = 1 if kind in ("program_change", "aftertouch") else 2
        values = list(stream.read(size))
        if len(values) != size or max(values) > 127:
            raise ValueError("Invalid MIDI channel data")
        if kind == "pitchwheel":
            values = [values[0] + 128 * values[1]]
        yield tick, index, 16 * port + (code & 15), kind, values
    yield tick, index, 0, None, []


def import_score(data, rate):
    stream = io.BytesIO(data)

    def chunk(tag):
        if stream.read(4) != tag:
            raise ValueError("Missing MIDI chunk")
        size = int.from_bytes(stream.read(4), "big")
        if size > len(data) - stream.tell():
            raise ValueError("Truncated MIDI chunk")
        return stream.read(size)

    header = chunk(b"MThd")
    if len(header) < 6:
        raise ValueError("Truncated MIDI header")
    kind, count, ppq = struct.unpack_from(">HHH", header)
    if kind not in (0, 1) or not 0 < ppq < 32768 or not count or (kind == 0 and count != 1):
        raise ValueError("Use synchronous type 0 or 1 MIDI with quarter-note timing")
    events = []
    for index in range(count):
        events.extend(_track_events(chunk(b"MTrk"), index))
    tempo = 500000
    last = elapsed = 0
    programs = defaultdict(int)
    active = defaultdict(deque)
    notes = []
    changes = []
    controls = []
    position = 0
    for tick, _, channel, kind, values in sorted(events, key=lambda row: row[:2]):
        elapsed += (tick - last) * tempo
        position = round(elapsed * rate / (ppq * 1e6))
        last = tick
        if kind is None:
            continue
        if kind == "tempo":
            tempo = values[0]
            if not tempo:
                raise ValueError("Invalid zero MIDI tempo")
            changes.append([position, tempo])
            continue
        if channel >= 256:
            raise ValueError("Use at most 16 MIDI ports")
        if kind == "program_change":
            programs[channel] = values[0]
        elif kind in ("note_on", "note_off"):
            pitch, velocity = values
            queue = active[channel, pitch]
            if kind == "note_on" and velocity:
                note = dict(
                    pitch=pitch,
                    velocity=velocity,
                    start=position,
                    program=128 if channel % 16 == 9 else programs[channel],
                )
                queue.append(note)
                notes.append(note)
            else:
                kind = "note_off"
                if queue:
                    note = queue.popleft()
                    note["end"] = max(note["start"] + 1, position)
                values = [pitch]
        controls.append((position, kind, channel, *values))
    for note in notes:
        note.setdefault("end", max(position, note["start"] + 1))
    duration = max(position, max((n["end"] for n in notes), default=1))
    bpm = 6e7 / changes[0][1] if changes and changes[0][0] == 0 else 120
    return dict(
        sample_rate=rate, samples=duration, bpm=bpm, program=0, notes=notes, tempos=changes, events=controls, smf=data
    )


def render(score, path, rate, gain, tail, bends):
    from .studio.soundfont import Bank, performances, play

    parsed = import_score(score.get("smf") or encode_midi(score, bends), rate)
    length = parsed["samples"] + round(rate * tail)
    if length > rate * 3600 or length * 8 > mm.get_free_memory(torch.device("cpu")):
        raise ValueError("Render a shorter score, up to one hour")
    bank = Bank(path)
    wave = torch.zeros(2, length, dtype=torch.float32)
    progress = utils.ProgressBar(len(parsed["notes"]))
    for note in performances(parsed["events"], parsed["samples"]):
        mm.throw_exception_if_processing_interrupted()
        play(bank, note, wave.numpy(), rate, gain)
        progress.update(1)
    return dict(sample_rate=rate, waveform=wave[None])
