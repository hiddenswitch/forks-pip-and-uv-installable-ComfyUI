"""Exercise the native sampler with generated checkpoints and small real tensors."""
import pytest
import torch

from comfy import sample, supported_models
from comfy.ldm.audio.embedders import NumberConditioner
from comfy.nested_tensor import NestedTensor
from tests.inference.mini_weights import miniature_diffusion_model


@torch.inference_mode()
def _sample(model, noise, text, *, cond=None, cfg=1.0, sampler='euler', latent=None, **kwargs):
    steps = 4
    progress = []

    def parts(value):
        return value.unbind() if value.is_nested else [value]

    def record(step, denoised, current, total):
        for x0, x, initial in zip(parts(denoised), parts(current), parts(noise), strict=True):
            assert x0.shape == x.shape == initial.shape
            assert torch.isfinite(x0).all() and torch.isfinite(x).all()
        progress.append((step, total))

    negative = {'pooled_output': torch.zeros_like(cond['pooled_output'])} if cond and 'pooled_output' in cond else {}
    result = sample.sample(model, noise, steps, cfg, sampler, 'simple', [[text, cond or {}]],
                           [[torch.zeros_like(text), negative]], noise * 0 if latent is None else latent,
                           callback=record, disable_pbar=True, seed=12, **kwargs)
    assert progress == [(i, steps) for i in range(steps)]
    for out, initial in zip(parts(result), parts(noise), strict=True):
        assert out.shape == initial.shape and torch.isfinite(out).all() and out.std() > 0
    return result


@pytest.mark.parametrize('flow_map', [False, True])
def test_flux3_reference_sampling(flow_map):
    config = dict(hidden_size=3072, num_heads=24, flow_map=flow_map, fused_qkv=flow_map)
    generator = torch.Generator().manual_seed(11)
    noise = torch.randn(1, 128, 5, 7, generator=generator)
    text = torch.randn(1, 4, 20480, generator=generator)
    refs = [torch.randn(1, 128, h, w, generator=generator) for h, w in [(2, 4), (3, 2)]]
    with miniature_diffusion_model(supported_models.Flux3, config=config) as model:
        dit = model.model.diffusion_model
        assert dit.flow_map is flow_map
        calls = []
        # A flow map needs the next sigma, so its reference projection runs on every step.
        with dit.emb_in['image_cond'].register_forward_hook(lambda module, inputs, output: calls.append(output.shape)):
            result = _sample(model, noise, text, cond={'reference_latents': refs})
        assert calls == [(1, 14, 128)] * (4 if flow_map else 1)
        torch.testing.assert_close(_sample(model, noise, text, cond={'reference_latents': refs}), result)
        reordered = _sample(model, noise, text, cond={'reference_latents': refs[::-1]})
        assert not torch.allclose(result, reordered)
        assert not torch.allclose(result, _sample(model, noise, text))


@pytest.mark.parametrize('family,shape,context', [
    (supported_models.QwenImage, (1, 16, 1, 7, 9), 3584),
    (supported_models.QwenImage21, (1, 64, 4, 5), 4096),
])
def test_qwen_image_guided_edit(family, shape, context):
    generator = torch.Generator().manual_seed(22)
    noise = torch.randn(shape, generator=generator)
    text = torch.randn(1, 5, context, generator=generator)
    ref = torch.randn(*shape[:-2], 4, 6, generator=generator)
    with miniature_diffusion_model(family) as model:
        cond = {'reference_latents': [ref]}
        result = _sample(model, noise, text, cond=cond, cfg=1.8, denoise=0.5)
        changed = _sample(model, noise, -text, cond=cond, cfg=1.8, denoise=0.5)
        assert not torch.allclose(result, changed)
        assert not torch.allclose(result, _sample(model, noise, text, cfg=1.8, denoise=0.5))


def test_wan_video_masked_sampling():
    config = dict(dim=1536, ffn_dim=8960, num_heads=12, num_layers=30)
    generator = torch.Generator().manual_seed(33)
    noise = torch.randn(1, 16, 2, 5, 7, generator=generator)
    latent = torch.randn(noise.shape, generator=generator)
    text = torch.randn(1, 4, 4096, generator=generator)
    mask = torch.ones_like(noise[:, :1])
    mask[:, :, 0] = 0
    with miniature_diffusion_model(supported_models.WAN21_T2V, config=config) as model:
        result = _sample(model, noise, text, latent=latent, noise_mask=mask, sampler='dpmpp_2m')
        torch.testing.assert_close(result[:, :, 0], latent[:, :, 0])
        assert not torch.allclose(result[:, :, 1], latent[:, :, 1])


@pytest.mark.parametrize('family', [supported_models.Magi2, supported_models.Magi2Refiner])
def test_magi2_joint_video_and_audio(family):
    generator = torch.Generator().manual_seed(45)
    video = torch.randn(1, 48, 2, 4, 6, generator=generator)
    audio = torch.randn(1, 64, 7, generator=generator)
    text = torch.randn(1, 5, 5120, generator=generator)
    noise = NestedTensor([video, audio])
    with miniature_diffusion_model(family) as model:
        result = _sample(model, noise, text)
        changed = _sample(model, noise, -text)
        for a, b in zip(result.unbind(), changed.unbind(), strict=True):
            assert not torch.allclose(a, b)


@pytest.mark.parametrize('family', [supported_models.SD15, supported_models.SDXL])
def test_unet_classifier_free_guidance(family):
    config = dict(in_channels=4, out_channels=4, image_size=32, num_res_blocks=2, use_spatial_transformer=True, legacy=False)
    generator = torch.Generator().manual_seed(55)
    cond = {}
    if family is supported_models.SDXL:
        config.update(channel_mult=[1, 2, 4], transformer_depth_output=[0] * 3 + [2] * 3 + [10] * 3,
                      transformer_depth_middle=10, num_classes='sequential')
        cond['pooled_output'] = torch.randn(1, 1280, generator=generator)
    else:
        config.update(channel_mult=[1, 2, 4, 4], transformer_depth=[1] * 6 + [0] * 2,
                      transformer_depth_output=[1] * 9 + [0] * 3, transformer_depth_middle=1)
    noise = torch.randn(1, 4, 9, 11, generator=generator)
    text = torch.randn(1, 5, family.unet_config['context_dim'], generator=generator)
    with miniature_diffusion_model(family, config=config) as model:
        guided = _sample(model, noise, text, cond=cond, cfg=3.5)
        conditional = _sample(model, noise, text, cond=cond)
        assert not torch.allclose(guided, conditional)


@pytest.mark.parametrize('family', [supported_models.StableAudio, supported_models.StableAudio3])
def test_stable_audio_duration(family):
    config = {}
    names = ['seconds_start', 'seconds_total']
    if family is supported_models.StableAudio3:
        config = dict(io_channels=256, global_cond_dim=768, global_cond_type='adaLN',
                      project_cond_tokens=True, local_add_cond_dim=257, timestep_features_type='expo')
        names = ['seconds_total']
    with torch.device('meta'):
        conditioner = NumberConditioner(768, fourier_features_type=config.get('timestep_features_type', 'learned'))
        state = {f'conditioner.conditioners.{name}.{key}': value
                 for name in names for key, value in conditioner.state_dict().items()}
    generator = torch.Generator().manual_seed(44)
    noise = torch.randn(1, family.latent_format.latent_channels, 32, generator=generator)
    text = torch.randn(1, 4, 768, generator=generator)
    with miniature_diffusion_model(family, config=config, conditioning=state) as model:
        result = _sample(model, noise, text, cond={'seconds_total': 5}, sampler='heun')
        longer = _sample(model, noise, text, cond={'seconds_total': 90}, sampler='heun')
        assert not torch.allclose(result, longer)
