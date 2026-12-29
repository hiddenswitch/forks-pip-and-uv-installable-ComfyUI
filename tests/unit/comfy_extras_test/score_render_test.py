import struct

import pytest

from comfy import midi, score_render


def test_midi_events_and_tempo():
    track = bytes.fromhex("00 c0 0b 00 90 38 54 8170 b0 40 7f 8170 ff5103 0f4240 8170 e0 7b40 8170 90 3800 00 ff2f00")
    song = b"MThd" + struct.pack(">IHHH", 6, 1, 1, 480) + b"MTrk" + struct.pack(">I", len(track)) + track
    score = score_render.import_score(song, 48000)
    assert score["notes"] == [dict(program=11, start=0, end=72000, pitch=56, velocity=84)]
    assert (12000, "control_change", 0, 64, 127) in score["events"]
    assert (48000, "pitchwheel", 0, 8315) in score["events"]
    assert midi.encode_midi(score) == song


def test_percussion():
    notes = [dict(program=p, pitch=36, velocity=80, start=0, end=24000) for p in (14, 128)]
    song = dict(notes=notes, samples=48000, bpm=120, program=0, sample_rate=48000)
    parsed = score_render.import_score(midi.encode_midi(song), 48000)
    assert parsed["notes"] == notes
    assert parsed["samples"] == 48000


def test_excessive_length():
    song = dict(notes=[], samples=48000 * 3601, bpm=120, program=0, sample_rate=48000)

    with pytest.raises(ValueError, match="shorter"):
        score_render.render(song, "unused.sf2", 48000, 1, 0, False)


def test_running_status_and_truncation():
    track = bytes.fromhex("00 ff2101 01 00 90 3842 10 3800 00 ff2f00")
    data = b"MThd" + struct.pack(">IHHH", 6, 0, 1, 480) + b"MTrk" + struct.pack(">I", len(track)) + track
    assert score_render.import_score(data, 48000)["events"] == [(0, "note_on", 16, 56, 66), (800, "note_off", 16, 56)]
    with pytest.raises(ValueError):
        score_render.import_score(data[:-1], 48000)


@pytest.mark.parametrize("compressed", [False, True])
def test_sample_playback_with_sustain(tmp_path, compressed):
    import io

    import numpy as np
    import soundfile as sf
    from comfy.studio.soundfont import Bank, performances, play

    def chunk(key, data):
        return key + struct.pack("<I", len(data)) + data + bytes(len(data) % 2)

    samples = np.sin(np.arange(800) * np.pi / 20)
    if compressed:
        stream = io.BytesIO()
        sf.write(stream, samples, 8000, format="OGG", subtype="VORBIS")
        data = stream.getvalue()
    else:
        data = (samples * 30000).astype("<i2").tobytes()
    end = len(data) if compressed else len(samples)
    header = struct.pack("<20s5IBbHH", b"tone", 0, end, 40, 760, 8000, 60, 0, 0, 17 if compressed else 1)
    parts = [
        chunk(b"smpl", data),
        chunk(b"shdr", header + bytes(len(header))),
        chunk(b"phdr", bytes(38) + struct.pack("<20sHHH12x", b"end", 0, 0, 1)),
        chunk(b"inst", bytes(22) + struct.pack("<20sH", b"end", 1)),
        chunk(b"pbag", struct.pack("<4H", 0, 0, 1, 0)),
        chunk(b"ibag", struct.pack("<4H", 0, 0, 2, 0)),
        chunk(b"pgen", struct.pack("<HH", 41, 0)),
        chunk(b"igen", struct.pack("<4H", 54, 1, 53, 0)),
    ]
    path = tmp_path / "sample"
    path.write_bytes(chunk(b"RIFF", b"sfbk" + chunk(b"LIST", b"pdta" + b"".join(parts))))
    events = [
        (0, "control_change", 0, 64, 127),
        (0, "note_on", 0, 60, 100),
        (400, "note_off", 0, 60),
        (1200, "control_change", 0, 64, 0),
    ]
    (note,) = performances(events, 1600)
    wave = np.zeros((2, 1600))
    play(Bank(path), note, wave, 8000, 1)
    assert np.max(wave[:, 900:1100]) > 0.1
    assert not wave[:, 1300:].any()
    np.testing.assert_equal(wave[0], wave[1])
