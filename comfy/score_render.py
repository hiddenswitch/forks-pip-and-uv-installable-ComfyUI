"""Standard MIDI File import and offline, floating point SoundFont playback."""

from collections import defaultdict, deque
import ctypes as c
from ctypes.util import find_library
from functools import lru_cache
import io
import os

import torch

from . import model_management as mm, utils
from .midi import encode_midi


def import_score(data, rate):
    try:
        import mido
    except ImportError as error:
        raise RuntimeError("Install mido>=1.3,<2 to load or play MIDI files") from error
    file = mido.MidiFile(file=io.BytesIO(data))
    if file.type == 2 or file.ticks_per_beat <= 0:
        raise ValueError("Use synchronous type 0 or 1 MIDI with quarter-note timing")
    events = []
    for track_index, track in enumerate(file.tracks):
        tick = port = 0
        for message in track:
            tick += message.time
            if message.type == "midi_port":
                port = message.port
            if hasattr(message, "channel") or message.type == "set_tempo":
                events.append((tick, track_index, port, message))
        events.append((tick, track_index, port, None))
    tempo = 500000
    last = elapsed = 0
    programs = defaultdict(int)
    active = defaultdict(deque)
    notes = []
    changes = []
    controls = []
    position = 0
    for tick, _, port, msg in sorted(events, key=lambda row: row[:2]):
        elapsed += (tick - last) * tempo
        position = round(elapsed * rate / (file.ticks_per_beat * 1e6))
        last = tick
        if msg is None:
            continue
        if msg.type == "set_tempo":
            if msg.tempo <= 0:
                raise ValueError("Invalid zero MIDI tempo")
            tempo = msg.tempo
            changes.append([position, tempo])
            continue
        channel = msg.channel + port * 16
        if channel >= 256:
            raise ValueError("Use at most 16 MIDI ports")
        kind = msg.type
        if kind == "program_change":
            programs[channel] = msg.program
            values = [msg.program]
        elif kind == "control_change":
            values = [msg.control, msg.value]
        elif kind == "pitchwheel":
            values = [msg.pitch + 8192]
        elif kind in ("note_on", "note_off"):
            queue = active[channel, msg.note]
            if kind == "note_on" and msg.velocity:
                note = dict(
                    pitch=msg.note,
                    velocity=msg.velocity,
                    start=position,
                    program=128 if msg.channel == 9 else programs[channel],
                )
                queue.append(note)
                notes.append(note)
                values = [msg.note, msg.velocity]
            else:
                kind = "note_off"
                if queue:
                    note = queue.popleft()
                    note["end"] = max(note["start"] + 1, position)
                values = [msg.note]
        elif kind == "aftertouch":
            values = [msg.value]
        elif kind == "polytouch":
            values = [msg.note, msg.value]
        else:
            continue
        controls.append((position, kind, channel, *values))
    for note in notes:
        note.setdefault("end", max(position, note["start"] + 1))
    duration = max(position, max((n["end"] for n in notes), default=1))
    bpm = 6e7 / changes[0][1] if changes and changes[0][0] == 0 else 120
    return dict(
        sample_rate=rate, samples=duration, bpm=bpm, program=0, notes=notes, tempos=changes, events=controls, smf=data
    )


@lru_cache(maxsize=1)
def library():
    name = find_library("fluidsynth")
    if not name:
        raise RuntimeError("Install FluidSynth 2 and stage an SF2 or SF3 file in models/soundfonts")
    lib = c.CDLL(name)
    ptr, num, key = c.c_void_p, c.c_int, c.c_char_p
    signatures = [
        ("new_fluid_settings", ptr, []),
        ("delete_fluid_settings", None, [ptr]),
        ("fluid_settings_setnum", num, [ptr, key, c.c_double]),
        ("fluid_settings_setint", num, [ptr, key, num]),
        ("new_fluid_synth", ptr, [ptr]),
        ("delete_fluid_synth", None, [ptr]),
        ("fluid_synth_sfload", num, [ptr, key, num]),
        ("fluid_synth_write_float", num, [ptr, num, ptr, num, num, ptr, num, num]),
    ]
    for method, count in [
        ("noteon", 3),
        ("noteoff", 2),
        ("cc", 3),
        ("pitch_bend", 2),
        ("program_change", 2),
        ("channel_pressure", 2),
        ("key_pressure", 3),
        ("all_notes_off", 1),
    ]:
        signatures.append(("fluid_synth_" + method, num, [ptr] + [num] * count))
    for method, result, args in signatures:
        func = getattr(lib, method)
        func.argtypes = args
        func.restype = result
    return lib


def render(score, path, rate, gain, tail, bends):
    data = score.get("smf") or encode_midi(score, bends)
    parsed = import_score(data, rate)
    lib = library()
    settings = lib.new_fluid_settings()
    if not settings:
        raise RuntimeError("Cannot allocate FluidSynth settings")
    synth = None
    try:
        channels = max((e[2] for e in parsed["events"]), default=0)
        if (
            lib.fluid_settings_setnum(settings, b"synth.sample-rate", rate)
            or lib.fluid_settings_setnum(settings, b"synth.gain", gain)
            or lib.fluid_settings_setint(settings, b"synth.midi-channels", (channels // 16 + 1) * 16)
        ):
            raise ValueError("Unsupported synthesis settings")
        synth = lib.new_fluid_synth(settings)
        if not synth or lib.fluid_synth_sfload(synth, os.fsencode(path), 1) < 0:
            raise ValueError("Could not load SoundFont")
        return synthesize(parsed, rate, tail, lib, synth)
    finally:
        if synth:
            lib.delete_fluid_synth(synth)
        lib.delete_fluid_settings(settings)


def synthesize(score, rate, tail, lib, synth):
    methods = {
        "note_on": lib.fluid_synth_noteon,
        "note_off": lib.fluid_synth_noteoff,
        "control_change": lib.fluid_synth_cc,
        "program_change": lib.fluid_synth_program_change,
        "pitchwheel": lib.fluid_synth_pitch_bend,
        "aftertouch": lib.fluid_synth_channel_pressure,
        "polytouch": lib.fluid_synth_key_pressure,
    }
    length = score["samples"] + round(rate * tail)
    if length > rate * 3600 or length * 8 > mm.get_free_memory(torch.device("cpu")):
        raise ValueError("Render a shorter score, up to one hour")
    wave = torch.empty(2, length, dtype=torch.float32)
    left, right = wave[0].data_ptr(), wave[1].data_ptr()
    progress = utils.ProgressBar(length)
    cursor = 0

    def advance(stop):
        nonlocal cursor
        while cursor < stop:
            mm.throw_exception_if_processing_interrupted()
            n = min(8192, stop - cursor)
            if lib.fluid_synth_write_float(synth, n, left, cursor, 1, right, cursor, 1):
                raise RuntimeError("FluidSynth render failed")
            cursor += n
            if cursor // 8192 != (cursor - n) // 8192 or cursor == length:
                progress.update_absolute(cursor)

    for sample, kind, *args in score["events"]:
        advance(sample)
        methods[kind](synth, *args)
    advance(score["samples"])
    lib.fluid_synth_all_notes_off(synth, -1)
    advance(length)
    return dict(sample_rate=rate, waveform=wave[None])
