import pytest
import torch

from comfy.ldm.singer_transfer.flow import Flow, Regulator, quantize
from comfy.ldm.singer_transfer.pipeline import RATE, prepare, windows
from comfy.ldm.singer_transfer.speaker import fbank


def test_kaldi_features():
    features = fbank(torch.linspace(-1, 1, 16000)[None])
    assert features.shape == (1, 98, 80)
    assert features.mean(1).abs().max() < 1e-5


def test_singer_windows_and_pitch_alignment():
    spans = list(windows(RATE * 55 + 100))
    assert spans == [(0, 25 * RATE), (24 * RATE, 49 * RATE), (48 * RATE, 55 * RATE + 100)]
    with pytest.raises(ValueError, match="Pitch track"):
        prepare(dict(sample_rate=RATE, waveform=torch.ones(1, 2, RATE)), dict(samples=RATE - 1, sample_rate=RATE))
    assert quantize(torch.tensor([0.0, 50.0, 1100.0, 2000.0])).tolist() == [1, 1, 255, 0]


@pytest.mark.parametrize("residual", [True, False])
@torch.inference_mode()
def test_condition_and_sample(residual):
    regulator = Regulator(residual, width=32)
    model = Flow(width=32, hidden=64, heads=2, depth=3)
    for net in (model, regulator):
        for p in net.parameters():
            p.normal_(0, 0.02)
    if residual:
        regulator.residual_alpha.fill_(0.5)
    style = torch.randn(1, 192)
    features, delta = regulator(torch.randn(1, 10, 32), torch.tensor([[0.0, 220.0, 440.0]]), 12, style)
    if residual:
        assert delta[:, :4].count_nonzero() == 0
    else:
        assert delta is None
    mel = model.sample(features, delta, style, torch.randn(1, 128, 5), 2, 0.7, 42)
    assert mel.shape == (1, 128, 7)
    assert torch.isfinite(mel).all()
