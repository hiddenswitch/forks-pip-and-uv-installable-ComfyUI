import torch
from comfy.ldm.rosvot.model import Predictor
from comfy.ldm.rosvot.pipeline import boundaries, append_notes, coarse_pitch
from comfy_extras.nodes.nodes_rosvot import SingingToMidi


def test_singing_boundaries():
    logits = torch.full((1, 96), -5.0)
    logits[:, [0, 13, 22, 46, 85]] = 5.0
    words = boundaries(logits, 0.9, 80)
    assert words.nonzero()[:, 1].tolist() == [18, 46]
    logits.zero_()
    logits[:, [16, 66]] = 7.0
    notes = boundaries(logits, 0.85, 80, words)
    assert notes.nonzero()[:, 1].tolist() == [18, 46, 66]
    assert SingingToMidi.define_schema().node_id == "SingingToMidi"


def test_transcription_context():
    notes = [(10, 32, 64)]
    bd = torch.zeros(32, dtype=torch.long)
    bd[12] = 1
    append_notes(notes, 32, 50, 24, bd, torch.tensor([64, 65]))
    assert notes == [(10, 36, 64), (36, 50, 65)]
    bins, uv = coarse_pitch(torch.zeros(20), 31, 32)
    assert bins.eq(1).all()
    assert uv.sum() == 31


def test_miniature_rosvot():
    model = Predictor(False, 8).eval()
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.02)
    mel = torch.randn(1, 64, 40)
    ids = torch.zeros(1, 64, dtype=torch.long)
    words = ids.clone()
    words[:, 32] = 1
    logits, features = model(mel, ids, ids, words)
    assert logits.isfinite().all() and logits.shape == ids.shape
    assert model.pitch_decoder(features, words).shape == (1, 2)
