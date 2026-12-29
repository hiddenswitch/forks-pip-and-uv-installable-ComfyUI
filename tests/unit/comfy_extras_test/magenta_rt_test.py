import pytest
import torch

from comfy.ldm.magenta_rt.codec import codes_to_embeddings, rvq_encode, stft_forward
from comfy.ldm.magenta_rt.model import MRT3Config, MRT3Depthformer, build_conditioning
from comfy.ldm.magenta_rt.pipeline import MagentaRT, FRAME
from comfy_extras.nodes.nodes_magenta_rt import parse_style, MagentaAccompany


def test_style_and_codec():
    assert parse_style("  ") == []
    assert parse_style("1023, -1, 15") == [1023, -1, 15]
    for text in ["1024", "-2", "0," * 12 + "1"]:
        with pytest.raises(ValueError):
            parse_style(text)
    assert MagentaAccompany.define_schema().node_id == "MagentaAccompany"
    table = torch.tensor([[[0.0, 0.0], [10.0, 10.0]], [[0.0, 0.0], [0.0, 1.0]]])
    x = torch.tensor([[[10.0, 11.0], [0.0, 1.0]]])
    codes = rvq_encode(x, table, 2)
    torch.testing.assert_close(codes_to_embeddings(codes, table), x)
    assert stft_forward(torch.zeros(1, FRAME, 2)).shape == (1, 4, 4, 480)


def test_causal_accompaniment():
    cfg = MRT3Config(
        model_dims=16,
        hidden_dims=32,
        num_heads=2,
        head_dim=8,
        encoder_layers=1,
        temporal_layers=1,
        past_horizon=2,
        depth_dims=16,
        depth_hidden=32,
        depth_heads=2,
        depth_layers=1,
        num_codebooks=3,
        codebook_size=8,
        vocab_size=30,
        musiccoca_dims=8,
    )
    model = MRT3Depthformer(cfg)
    rng = torch.Generator().manual_seed(31)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.1, generator=rng)
    cond = torch.tensor([build_conditioning(cfg, None, None, r, 1.4, 0.6, 3.6) for r in ("drums", None)])[:, None]

    def render():
        state = model.init_state(2, "cpu", torch.float32)
        frames = []
        sampler = torch.Generator().manual_seed(42)
        for _ in range(4):
            codes, state = model.step(
                cond, state, torch.ones(1), torch.tensor([5]), torch.ones(1), sampler, torch.tensor([-0.7, -0.7, 3.0])
            )
            assert torch.equal(codes[0], codes[1])
            frames.append(codes[0])
        return torch.cat(frames)

    result = render()
    assert torch.equal(result, render())
    local = result - 6 - torch.arange(3) * 8
    assert local.min() >= 0 and local.max() < 8


def test_lookahead_flush(monkeypatch):
    model = object.__new__(MagentaRT)

    def encode(x, progress):
        assert x.shape == (1, FRAME * 4, 2)
        assert not x[:, 2 * FRAME :].any()
        return None, None

    monkeypatch.setattr(model, "encode", encode)
    monkeypatch.setattr(model, "generate", lambda *args: None)
    monkeypatch.setattr(model, "decode", lambda *args: torch.zeros(1, 2, FRAME * 2))
    assert model.accompany(torch.ones(1, 1, 1801), 44100).shape == (1, 2, 1801)
