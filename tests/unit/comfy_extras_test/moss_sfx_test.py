import torch

from comfy.ldm.audio.moss_sfx import Decoder, Transformer, schedule
from comfy.ldm.flux.math import rope


def test_moss_schedule():
    sigmas, times = schedule(4, 5)
    torch.testing.assert_close(sigmas, torch.tensor([1, 15 / 16, 5 / 6, 5 / 8, 0]))
    assert times.shape == (4, 256)
    torch.testing.assert_close(times[:, 0], (sigmas[:-1] * 1000).double().cos().float())


@torch.inference_mode()
def test_effect_latent_and_decoder():
    model = Transformer(width=32, heads=2, hidden=64, depth=2, context=16, channels=8)
    decoder = Decoder(width=64, channels=8)
    for module in (model, decoder):
        for p in module.parameters():
            p.normal_(0, 0.05)
    _, time = schedule(1, 5)
    context = model.text_embedding(torch.randn(1, 6, 16))
    freqs = rope(torch.arange(5)[None], 16, 10000).unsqueeze(2)
    latent = model(torch.randn(1, 8, 5), time, context, freqs)
    assert latent.shape == (1, 8, 5)
    wave = decoder(latent)
    assert wave.shape == (1, 1, 4800)
    assert wave.abs().max() <= 1
