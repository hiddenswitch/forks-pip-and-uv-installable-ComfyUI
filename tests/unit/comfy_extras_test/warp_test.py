import ctypes
from ctypes.util import find_library

import numpy as np
import pytest
import torch

from comfy.studio import harmony, warp
from comfy_extras.nodes.nodes_warp import MusicLoop


def test_triads():
    rate = 11025
    t = torch.arange(rate) / rate
    triads = [[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62], [60, 64, 67]]
    wave = torch.cat([sum(torch.sin(2 * torch.pi * t * 440 * 2 ** ((n - 69) / 12)) for n in chord) for chord in triads])
    grid = dict(sample_rate=rate, samples=len(wave), beats=[i * rate for i in range(5)], downbeats=[0, rate * 4])
    result = harmony.analyze(dict(waveform=wave[None, None], sample_rate=rate), grid, 1)
    assert [c["label"] for c in result["chords"]] == ["C", "Am", "F", "G", "C"]
    assert result["key"] == "C major"
    assert result["sections"][-1]["end"] == len(wave)
    assert harmony.identify(np.zeros((2, 12)))["root"] is None


def test_loop():
    x = torch.arange(6000.0)[None, None]
    result = MusicLoop.execute(dict(waveform=x, sample_rate=10000), 0, 120, 1, 10)[0]["waveform"]
    assert result.shape[-1] == 5000
    assert result[..., 0] - result[..., -1] == 1
    assert torch.equal(result[..., 100:], x[..., 100:5000])


def test_alignment(monkeypatch):
    source = dict(
        sample_rate=8000, samples=16000, beats=[0, 4000, 8000, 12000], downbeats=[4000], key="A minor", root=9
    )
    target = dict(source, beats=[0, 3000, 6000, 9000], downbeats=[3000], key="G major", root=7)

    def stretch(recording, ratio, pitch, preserve, formants, anchors):
        assert anchors == [(4000, 3000)] and ratio == 0.75
        return {"waveform": torch.ones(1, 1, 6000)}

    monkeypatch.setattr(warp, "stretch", stretch)
    audio, shift = warp.align(dict(sample_rate=8000, waveform=torch.ones(1, 1, 16000)), source, target, True, True)
    assert shift == -5 and audio["waveform"].sum() == 6000 and audio["waveform"][..., 3000] == 1


@pytest.mark.skipif(not find_library("rubberband"), reason="Optional Rubber Band runtime")
def test_stretch():
    if not hasattr(ctypes.CDLL(find_library("rubberband")), "rubberband_set_formant_scale"):
        pytest.skip("R3 required")
    rate = 24000
    tone = torch.sin(2 * torch.pi * 440 * torch.arange(rate) / rate)
    out = warp.stretch(dict(sample_rate=rate, waveform=tone[None, None]), 1.25, 12, False, 0)
    y = out["waveform"][0, 0]
    assert y.numel() == 30000
    assert abs(torch.fft.rfft(y).abs().argmax().item() / 1.25 - 880) < 2
