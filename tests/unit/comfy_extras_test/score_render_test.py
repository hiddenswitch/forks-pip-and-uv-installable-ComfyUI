import io

import pytest

from comfy import midi, score_render


def test_midi_events_and_tempo():
    mido = pytest.importorskip("mido")
    song = mido.MidiFile(ticks_per_beat=480)
    track = song.add_track()
    track.extend(
        [
            mido.Message("program_change", program=11),
            mido.Message("note_on", note=56, velocity=84),
            mido.Message("control_change", control=64, value=127, time=240),
            mido.MetaMessage("set_tempo", tempo=1000000, time=240),
            mido.Message("pitchwheel", pitch=123, time=240),
            mido.Message("note_on", note=56, velocity=0, time=240),
        ]
    )
    buf = io.BytesIO()
    song.save(file=buf)
    score = score_render.import_score(buf.getvalue(), 48000)
    assert score["notes"] == [dict(program=11, start=0, end=72000, pitch=56, velocity=84)]
    assert (12000, "control_change", 0, 64, 127) in score["events"]
    assert (48000, "pitchwheel", 0, 8315) in score["events"]
    assert midi.encode_midi(score) == buf.getvalue()


def test_percussion():
    pytest.importorskip("mido")
    notes = [dict(program=p, pitch=36, velocity=80, start=0, end=24000) for p in (14, 128)]
    song = dict(notes=notes, samples=48000, bpm=120, program=0, sample_rate=48000)
    parsed = score_render.import_score(midi.encode_midi(song), 48000)
    assert parsed["notes"] == notes
    assert parsed["samples"] == 48000


def test_excessive_length():
    from unittest.mock import Mock

    with pytest.raises(ValueError, match="shorter"):
        score_render.synthesize(dict(samples=48000 * 3601), 48000, 0, Mock(), None)
