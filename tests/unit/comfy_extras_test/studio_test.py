import json
import math

import pytest
import torch

from comfy.studio import effects, master, timeline


def recording(x):
    return {"waveform": x.reshape(1, 1, -1), "sample_rate": 48000}


def test_aligned_render():
    source = recording(torch.arange(20.0))
    project = {"rate": 48000, "bpm": 120, "meter": 3, "clips": []}
    first = timeline.add_clip(project, source, "A", 5, 2, 10, "samples", 0, 0, 0, 0, "{}")
    second = timeline.add_clip(first, source, "B", 10, 0, 0, "samples", 0, 0, 0, 0, '{"pan":[[0,-1],[19,1]]}')
    mix, (_, rate, tracks) = timeline.render(second)
    assert project["clips"] == [] and len(first["clips"]) == 1
    assert timeline.position(1, "bars", rate, 120, 3) == 72000
    assert torch.equal(tracks["A"][..., 5:15], source["waveform"][..., 2:12].expand(1, 2, 10))
    assert tracks["B"][0, 0, -1] == 0 and tracks["B"][0, 1, -1] == 19
    assert torch.equal(mix["waveform"], tracks["A"] + tracks["B"])
    assert torch.equal(timeline.render(second, 12, "samples")[0]["waveform"], mix["waveform"][..., :12])
    with pytest.raises(ValueError):
        timeline.automation('{"gain_db":[[1,0],[1,-5]]}', "beats", rate, 120, 4)
    with pytest.raises(ValueError):
        timeline.render(first, 2**40, "seconds")


def test_inserts():
    audio = recording(torch.ones(4800))
    key = recording(torch.cat((torch.zeros(2400), torch.ones(2400))))
    duck = effects.dynamics_insert(audio, key, "compressor", -20, 2, 0, 0, 0)["waveform"]
    assert duck[0, 0, 0] == 1 and duck[0, 0, -1].item() == pytest.approx(10**-0.5)
    gate = effects.dynamics_insert(audio, key, "gate", -20, 3, 0, 0, 0)["waveform"]
    assert gate[0, 0, 0] < 1e-6 and gate[0, 0, -1] == 1
    assert effects.equalize(audio, 100, 0, 1) is audio
    impulse = recording(torch.arange(4800) == 0)
    delayed = effects.space(impulse, "delay", 1, 10, 0.5, 1, 0, 1)["waveform"]
    assert delayed[0, 0, 480] == 1 and delayed[0, 0, 960] == 0.5
    torch.testing.assert_close(
        effects.space(audio, "reverb", 1, 10, 0, 1, 0, 1, impulse)["waveform"], audio["waveform"]
    )


def test_mastering():
    tone = recording(0.1 * torch.sin(torch.arange(48000) * math.pi / 24))
    measured, report = master.master(tone, "normalize", -14, -1, 100)
    assert report[0]["before"]["lufs"] == pytest.approx(-23, abs=0.1)
    assert report[0]["after"]["lufs"] == pytest.approx(-14, abs=0.01)
    measured["waveform"][..., 26200] = 3
    _, report = master.master(measured, "limit", -14, -1, 100)
    assert report[0]["before"]["over_samples"] == 1
    assert report[0]["after"]["true_peak_dbtp"] <= -1
    _, report = master.master(recording(torch.zeros(10)), "normalize and limit", -14, -1, 100)
    assert report[0]["after"]["lufs"] is None
    json.dumps(report, allow_nan=False)
