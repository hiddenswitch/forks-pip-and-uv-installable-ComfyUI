import numpy as np
import pytest

from comfy.studio.music_evaluation import STYLES, arrangement, metrics


def test_reference_tracks():
    for style in STYLES:
        tracks = arrangement(style, 4)
        assert len({v["samples"] for v in tracks.values()}) == 1
        for track in tracks.values():
            assert all(0 <= note["start"] < note["end"] <= track["samples"] for note in track["notes"])


def test_metric_gain_and_error():
    source = np.arange(256, dtype=np.float32).reshape(-1, 2)
    measured = metrics(source, source * 0.5)
    assert measured["sdr_db"] == pytest.approx(6.0206, abs=0.001)
    assert measured["si_sdr_db"] > 100
    assert measured["difference_sdr_db"] == pytest.approx(6.0206, abs=0.001)
    with pytest.raises(ValueError):
        metrics(source, source[:-1])


def test_leakage_and_note_matching():
    from comfy.studio.music_evaluation import note_metrics

    x = np.array([1.0, -1.0, 1.0, -1.0])
    y = np.array([1.0, 1.0, -1.0, -1.0])
    assert metrics(x, x + 0.1 * y, x + y)["leakage_db"] == pytest.approx(-20)
    truth = arrangement("pop", 1)["bass"]
    detected = dict(truth, notes=[dict(note) for note in truth["notes"]])
    detected["notes"][0]["program"] = 2
    detected["notes"].append(detected["notes"][0])
    result = note_metrics(truth, detected)
    assert result["note_f1"] == pytest.approx(8 / 9)
    assert result["median_offset_error_ms"] == 0
    assert result["program_accuracy"] == 0.75
