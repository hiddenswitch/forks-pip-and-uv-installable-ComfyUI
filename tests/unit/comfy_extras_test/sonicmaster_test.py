import pytest
import torch

from comfy.ldm.audio.sonicmaster import SonicMaster, stitch
from comfy.studio.conversion.convert_sonicmaster import vae_key


def test_overlap_preserves_source_coordinates():
    expected = torch.arange(36).repeat(2, 1).float()
    out = torch.empty_like(expected)
    end = 0
    for start in range(0, 36, 10):
        end = stitch(out, expected[:, start : start + 14], start, end)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert end == 36


def test_crossfade_endpoints():
    out = torch.zeros(2, 17)
    assert stitch(out, torch.ones(2, 12), 5, 10) == 17
    torch.testing.assert_close(out[0, 5:10], torch.linspace(0, 1, 5))
    assert out[1, -1] == 1


def test_dry_bypass_and_invalid_channels():
    processor = object.__new__(SonicMaster)
    audio = {"waveform": torch.randn(2, 1, 1024), "sample_rate": 48000}
    assert processor.master(audio, "", 10, 1, 0) is audio
    with pytest.raises(ValueError, match="mono or stereo"):
        processor.master({"waveform": torch.zeros(1, 4, 8)}, "", 10, 1, 1)


def test_oobleck_conversion():
    assert vae_key("decoder.block.0.res_unit1.snake1.alpha") == "decoder.layers.1.layers.2.layers.0.alpha"
    assert vae_key("encoder.block.0.conv1.weight_v") == "encoder.layers.1.layers.4.parametrizations.weight.original1"
