import pytest
import torch

from comfy.ldm.soulx.score import align, from_midi


def melody():
    return dict(
        samples=36000,
        sample_rate=24000,
        program=0,
        notes=[dict(start=4800, end=14400, pitch=62), dict(start=14400, end=33600, pitch=64)],
    )


def test_singing_score():
    meta = from_midi(melody(), "en_L-AA1 _")
    assert meta["note_type"] == "1 2 3 1"
    assert meta["note_pitch"] == "0 62 64 0"
    phones = ["<PAD>", "<SP>", "<BOW>", "<EOW>", "<SEP>", "en_L", "en_AA1"]
    item = align(meta, {k: i for i, k in enumerate(phones)})
    assert item["mel2note"].shape == (1, 75)
    assert item["mel2note"][0, :12].tolist() == [1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 4, 5]
    assert item["note_pitch"][0, 4:9].tolist() == [62] * 5
    assert item["phoneme"][0, 4:9].tolist() == [2, 5, 6, 4, 3]


def test_invalid_sustain_and_polyphony():
    with pytest.raises(ValueError, match="sustain"):
        from_midi(melody(), "_ _")
    score = melody()
    score["notes"][1]["start"] = 9600
    with pytest.raises(ValueError, match="monophonic"):
        from_midi(score, "en_L-AA1 _")


def test_control_frames():
    data = dict(duration="0.12", note_pitch="0", note_type="1", phoneme="<SP>", f0="0 0 0 0")
    item = align(data, {"<SP>": 1, "<BOW>": 2, "<EOW>": 3})
    assert item["f0"].shape == item["mel2note"].shape == (1, 4)
    torch.testing.assert_close(item["f0"], torch.zeros(1, 4))
