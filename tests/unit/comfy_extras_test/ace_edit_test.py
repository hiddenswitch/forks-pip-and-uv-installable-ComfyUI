import pytest
import torch

from comfy.ldm.ace.ace_step15 import AceStepConditionGenerationModel, get_silence_latent
from comfy_extras.nodes.nodes_ace import AceStep15Edit
from comfy_extras.nodes.nodes_audio import AudioPunchIn


class Clip:
    def tokenize(self, caption, **kwargs):
        self.options = kwargs
        return caption

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.ones(1, 2, 3), {"conditioning_lyrics": torch.ones(1, 1, 3)}]]


@pytest.mark.parametrize("task", ["repaint", "extend", "extract", "lego", "complete"])
def test_edit_conditions(task):
    clip = Clip()
    x = torch.randn(2, 64, 100)
    positive, negative, latent = AceStep15Edit.execute(
        clip, {"samples": x}, task, "bass", "funk", "", 1, 3, 2, "en"
    ).result
    n = 150 if task == "extend" else 100
    assert clip.options["generate_audio_codes"] is False
    assert clip.options["duration"] == n / 25
    assert not negative[0][0].any()
    context = positive[0][1]["ace_source"]
    mask = positive[0][1]["ace_mask"]
    assert context.shape == latent["samples"].shape == (2, 64, n)
    assert mask is negative[0][1]["ace_mask"]
    expected = torch.ones(2, 1, n)
    if task in ("repaint", "lego"):
        expected[..., :25] = expected[..., 75:] = 0
    elif task == "extend":
        expected[..., :100] = 0
    assert torch.equal(mask, expected)
    if task in ("repaint", "extend"):
        assert latent["noise_mask"] is mask
        assert torch.equal(latent["samples"][..., :100], x)
        silence = get_silence_latent(n, x.device)
        assert torch.equal(context, torch.where(mask.bool(), silence, latent["samples"]))
    else:
        assert "BASS" in clip.options["ace_instruction"]
        assert torch.equal(context, x)
        assert not latent["samples"].any()


def test_edit_forward_uses_source_and_mask():
    class Model:
        prepare_condition = AceStepConditionGenerationModel.prepare_condition

        def encoder(self, text, *args):
            return text, None

        def decoder(self, **kwargs):
            return kwargs["context_latents"]

    x = torch.randn(2, 64, 101)
    mask = torch.rand(2, 1, 101)
    out = AceStepConditionGenerationModel.forward(
        Model(),
        torch.zeros_like(x),
        None,
        None,
        refer_audio=torch.zeros_like(x),
        ace_source=x,
        ace_mask=mask,
        is_covers=False,
    )
    assert torch.equal(out, torch.cat([x, mask.expand_as(x)], dim=1))


def test_punch_in_and_extension():
    x = torch.rand(1, 1, 1000)
    original = {"waveform": x.clone(), "sample_rate": 1000}
    render = {"waveform": torch.ones(2, 2, 1500), "sample_rate": 1000}
    y = AudioPunchIn.execute(original, render, "replace", 0.2, 0.8, 10, False)[0]["waveform"]
    assert torch.equal(y[..., :201], x.expand_as(y)[..., :201])
    assert torch.equal(y[..., 799:], x.expand_as(y)[..., 799:])
    assert (y[..., 210:790] == 1).all()
    z = AudioPunchIn.execute(original, render, "extend", 0, 0, 10, False)[0]["waveform"]
    assert torch.equal(z[..., :991], x.expand(2, 2, -1)[..., :991])
    assert (z[..., 999:] == 1).all()
    assert torch.equal(x, original["waveform"])
    with pytest.raises(ValueError, match="longer"):
        AudioPunchIn.execute(render, original, "extend", 0, 0, 10, False)


@pytest.mark.parametrize("mode", ["replace", "extend"])
def test_punch_in_level_matching(mode):
    source = torch.tensor([0.125, 0.5, 0.0, 1.0]).reshape(-1, 1, 1).expand(-1, 2, 1000)
    original = {"waveform": source, "sample_rate": 1000}
    render = {"waveform": torch.full((1, 2, 1500), 2.0), "sample_rate": 1000}
    y = AudioPunchIn.execute(original, render, mode, 0, 0, 0, True)[0]["waveform"]
    torch.testing.assert_close(y[:, 0, -1], torch.tensor([0.125, 0.5, 10 ** (-1 / 20), 10 ** (-1 / 20)]))
    render["waveform"].zero_()
    silent = AudioPunchIn.execute(original, render, mode, 0, 0, 0, True)[0]["waveform"]
    assert not silent[..., -1].any()
