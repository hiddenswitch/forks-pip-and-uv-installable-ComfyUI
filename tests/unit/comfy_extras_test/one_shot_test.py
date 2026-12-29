import pytest
import torch

from comfy_extras.nodes.nodes_one_shot import MusicOneShot


@pytest.mark.parametrize("cue,expected", [(0, 0), (20, 0), (500, 420)])
def test_peak_relative_attack(cue, expected):
    audio = dict(waveform=torch.zeros(1, 2, 1024), sample_rate=8000)
    audio["waveform"][0, 1, 300] = 2
    audio["waveform"][0, 0, 30] = 0.01
    clip, start, seconds = MusicOneShot.execute(audio, 8000, cue, -24, 10)
    assert seconds == 300 / 8000 and start == expected
    assert clip["waveform"][0, 1, round(cue - start)] == 2
    with pytest.raises(ValueError):
        MusicOneShot.execute(dict(audio, waveform=torch.zeros(1, 1, 128)), 8000, cue, -24, 10)
