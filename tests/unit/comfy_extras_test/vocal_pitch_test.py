import pytest
import torch

from comfy.ldm.audio import rmvpe
from comfy_extras.nodes import nodes_vocal_pitch as nodes


def test_vocal_network():
    model = rmvpe.Network(width=2, depth=1, hidden=4).eval()
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.05)
    model.filters.fill_(0.01)
    mel = model.features(torch.zeros(1, 23))
    assert torch.isfinite(mel).all()
    scores = model(mel)
    assert scores.shape == (1, mel.size(-1), 360)
    assert torch.isfinite(scores).all()


def test_salience_edges_and_threshold():
    salience = torch.zeros(4, 360)
    salience[0, 0] = 0.6
    salience[1, -1] = 0.8
    salience[2, 23] = 0.03
    hz, confidence = rmvpe.decode(salience, 0.03)
    torch.testing.assert_close(confidence, torch.tensor([0.6, 0.8, 0.03, 0.0]))
    assert hz[0] == pytest.approx(31.7, rel=0.002)
    assert hz[1] > 1900
    assert not hz[2:].any()


def test_vocal_guide():
    pitch = dict(
        sample_rate=48000,
        samples=1920,
        positions=torch.arange(4) * 480,
        hz=torch.tensor([440.0, 0.0, 433.0, 436.0]),
        voiced=torch.tensor([True, False, True, True]),
    )
    guide = dict(sample_rate=16000, program=0, notes=[dict(start=0, end=480, pitch=69)])
    assert nodes.tune(pitch, 0, 0) is pitch
    transposed = nodes.tune(pitch, 12, 1, guide)
    torch.testing.assert_close(transposed["hz"], torch.tensor([880.0, 0.0, 880.0, 872.0]))
    assert pitch["hz"][-1] == 436
    guide["notes"].append(dict(start=100, end=250, pitch=71))
    with pytest.raises(ValueError, match="monophonic"):
        nodes.tune(pitch, 0, 1, guide)
    assert nodes.VocalPitch.define_schema().node_id == "VocalPitch"
