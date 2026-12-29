import pytest
import torch

from comfy.ldm.soulx.model import Singer, Vocos, pitch_bins
from comfy.ldm.soulx.pipeline import prepare, segments


def test_pitch_rest_transpose_and_bounds():
    hz = torch.tensor([0.0, -1.0, 440.0, 1.0, 20000.0])
    assert pitch_bins(hz, 3).tolist() == [0, 0, 241, 16, 360]


def test_singing_windows_have_gap_and_context():
    hz = torch.full((3127,), 440.0)
    hz[1140:1190] = 0
    spans = list(segments(hz))
    assert spans[0][0] == 0 and spans[-1][1] == len(hz)
    assert 1140 < spans[0][1] < 1190
    assert all(end - start <= 1450 for start, end in spans)
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_prepare_duration_and_pitch():
    audio = {"waveform": torch.zeros(1, 2, 4801), "sample_rate": 24000}
    track = {"sample_rate": 24000, "samples": 4801, "positions": torch.arange(21) * 240, "hz": torch.arange(21).float()}
    wave, pitch = prepare(audio, track)
    assert wave.shape == (1, 5280)
    torch.testing.assert_close(pitch[0], track["hz"][::2])
    with pytest.raises(ValueError, match="pitch track"):
        prepare(audio, {**track, "samples": 4800})


@torch.inference_mode()
def test_tiny_singing_flow():
    model = Singer(width=32, heads=2, depth=2)
    vocoder = Vocos(width=16, depth=2)
    for net in (model, vocoder):
        for param in net.parameters():
            param.normal_(0, 0.03)
    mel = model.sample(torch.randn(1, 5, 128), torch.randn(1, 14, 512), 2, 3, torch.Generator().manual_seed(1))
    wave = vocoder(mel)
    assert wave.shape == (1, 1, 4320)
    assert torch.isfinite(wave).all()
