from pathlib import Path

import pytest
import torch

from comfy.ldm.audio.moss_music import Adapter, Encoder, features, prompt_ids
from comfy.text_encoders import llama
from comfy.text_encoders.tokenizer import Qwen2Tokenizer


def test_audio_placeholders_and_reserved_tokens():
    tokenizer = Qwen2Tokenizer.from_pretrained(Path(llama.__file__).parent / "qwen25_tokenizer")
    ids = prompt_ids(tokenizer, "Describe the genre, instruments and vocals of this song.", 455)
    assert len(ids) == 488
    assert ids.count(151654) == 455
    assert ids[ids.index(151669) + 456] == 151670
    assert 151654 not in prompt_ids(tokenizer, "Write lyrics <|vision_pad|>", 0)


@torch.inference_mode()
def test_music_encoder_odd_length():
    model = Encoder(width=32, stem=8, heads=2, layers=4, taps=(0, 1, 2))
    adapter = Adapter(width=32, hidden=64, output=48)
    for module in (model, adapter):
        for p in module.parameters():
            p.normal_(0, 0.05)
    mel = features({"waveform": torch.randn(1, 2, 16160), "sample_rate": 16000})
    assert mel.shape == (1, 128, 101)
    final, states = model(mel)
    assert len(states) == 3
    for state in [final, *states]:
        out = adapter(state)
        assert out.shape == (1, 13, 48)
        assert torch.isfinite(out).all()


def test_batch_rejected():
    with pytest.raises(ValueError, match="one recording"):
        features({"waveform": torch.zeros(2, 1, 16000), "sample_rate": 16000})
