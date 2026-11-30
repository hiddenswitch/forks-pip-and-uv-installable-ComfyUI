from __future__ import annotations

import types
import pytest
import torch
from torch import nn

import comfy.conds
import comfy.latent_formats
import comfy.model_base
import comfy.model_patcher
import comfy.model_sampling
import comfy.nodes.package
import comfy.patcher_extension
import comfy.samplers
from comfy_extras import nodes as comfy_extras_nodes
from comfy_extras.nodes import nodes_lanpaint
from comfy_extras.nodes.nodes_custom_sampler import (
    CFGGuider as CFGGuiderNode,
    CFGOverride,
    Guider_Basic,
    Guider_DualModel,
    KSamplerSelect,
    RandomNoise,
    SamplerCustomAdvanced,
)
from comfy_extras.nodes.nodes_differential_diffusion import DifferentialDiffusion
from comfy_extras.nodes.nodes_lanpaint import LanpaintGuidance, _reshape_mask_nearest


class _CoupledToyNet(nn.Module):
    """Lightweight CPU diffusion module with global spatial coupling so known-region
    latents steer unknown-region predictions just like DiT global self-attention."""

    def __init__(self, mode: str = "rf", flow_map: bool = False, coupling: float = 0.65):
        super().__init__()
        self.dtype = torch.float32
        self.mode = mode
        self.flow_map = flow_map
        self.coupling = coupling
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.calls: list[dict] = []

    def forward(self, xc: torch.Tensor, t: torch.Tensor, context=None, transformer_options=None, **kwargs):
        topts = transformer_options or {}
        sample_sigmas = topts.get("sample_sigmas")
        self.calls.append({
            "batch": int(xc.shape[0]),
            "t": t.detach().clone(),
            "sample_sigmas": None if sample_sigmas is None else sample_sigmas.detach().clone(),
        })

        cond_bias = 0.0
        if context is not None:
            cond_bias = context.mean(dim=(1, 2)).view(-1, 1, 1, 1).to(xc.dtype)

        global_mean = xc.mean(dim=(-2, -1), keepdim=True)
        target_x0 = (1.0 - self.coupling) * xc * 0.2 + self.coupling * global_mean + cond_bias

        if self.mode == "rf":
            t_view = t.view(-1, 1, 1, 1).clamp(min=1e-4)
            # CONST: denoised = x - sigma * model_output -> model_output = (x - target_x0) / t
            return (xc - target_x0) / t_view
        # EPS: denoised = model_input - sigma * model_output, where xc = x / sqrt(sigma^2 + sd^2)
        return torch.zeros_like(xc)


class _ToyModelConfig:
    def __init__(self, sampling_settings: dict | None = None):
        self.unet_config = {"disable_unet_model_creation": True, "out_channels": 4, "in_channels": 4}
        self.latent_format = comfy.latent_formats.LatentFormat()
        self.manual_cast_dtype = None
        self.custom_operations = None
        self.optimizations = {}
        self.sampling_settings = sampling_settings or {}
        self.memory_usage_factor = 0.1


class _ToyBaseModel(comfy.model_base.BaseModel):
    def __init__(self, model_type=comfy.model_base.ModelType.FLUX, sampling_settings=None, flow_map=False, custom_sampling=None):
        cfg = _ToyModelConfig(sampling_settings)
        super().__init__(cfg, model_type=model_type, device=torch.device("cpu"))
        mode = "rf" if model_type in (comfy.model_base.ModelType.FLUX, comfy.model_base.ModelType.FLOW) else "eps"
        self.diffusion_model = _CoupledToyNet(mode=mode, flow_map=flow_map)
        if custom_sampling is not None:
            self.model_sampling = custom_sampling(cfg)
        self.recorded_denoise_masks: list[object] = []

    def extra_conds(self, **kwargs):
        self.recorded_denoise_masks.append(kwargs.get("denoise_mask", None))
        out = super().extra_conds(**kwargs)
        cross_attn = kwargs.get("cross_attn", None)
        if cross_attn is not None:
            out["c_crossattn"] = comfy.conds.CONDRegular(cross_attn)
        return out

    def memory_required(self, input_shape, cond_shapes={}):
        return 1024


def _make_patcher(
    model_type=comfy.model_base.ModelType.FLUX,
    sampling_settings=None,
    flow_map=False,
    custom_sampling=None,
) -> comfy.model_patcher.ModelPatcher:
    base = _ToyBaseModel(
        model_type=model_type,
        sampling_settings=sampling_settings,
        flow_map=flow_map,
        custom_sampling=custom_sampling,
    )
    return comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def _make_cond(val: float) -> list:
    return [[torch.full((1, 4, 8), val, dtype=torch.float32), {}]]


def test_v3_node_discovery():
    exported = comfy.nodes.package._import_nodes_in_module(nodes_lanpaint)
    assert "LanpaintGuidance" in exported.NODE_CLASS_MAPPINGS
    assert exported.NODE_DISPLAY_NAME_MAPPINGS["LanpaintGuidance"] == "LanPaint Guidance"

    all_extras = comfy.nodes.package._import_and_enumerate_nodes_in_module(comfy_extras_nodes)
    assert "LanpaintGuidance" in all_extras.NODE_CLASS_MAPPINGS

    schema = LanpaintGuidance.define_schema()
    assert schema.node_id == "LanpaintGuidance"
    input_ids = [inp.id for inp in schema.inputs]
    assert input_ids[:6] == ["model", "num_steps", "lambda_scale", "step_size", "prompt_mode", "mask"]


def test_model_clone_isolation_and_idempotent_rewrap():
    patcher = _make_patcher()
    (patched_1,) = LanpaintGuidance.execute(patcher, num_steps=4, lambda_scale=6.0)
    assert patcher.get_all_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE) == []
    assert patcher.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE) == []
    assert len(patched_1.get_all_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE)) == 1
    assert len(patched_1.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE)) == 1

    (patched_2,) = LanpaintGuidance.execute(patched_1, num_steps=8, lambda_scale=10.0)
    assert len(patched_2.get_all_wrappers(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE)) == 1
    assert len(patched_2.get_all_wrappers(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE)) == 1


def test_noop_without_mask():
    torch.manual_seed(7)
    noise = torch.randn(1, 4, 8, 8)
    latent = torch.zeros(1, 4, 8, 8)
    sigmas = torch.linspace(1.0, 0.0, 5)
    pos, neg = _make_cond(0.3), _make_cond(0.0)
    sampler = comfy.samplers.ksampler("euler")

    p_plain = _make_patcher()
    g_plain = comfy.samplers.CFGGuider(p_plain)
    g_plain.set_conds(pos, neg)
    g_plain.set_cfg(2.5)
    out_plain = g_plain.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=None, disable_pbar=True, seed=7)

    p_lp_base = _make_patcher()
    (p_lp,) = LanpaintGuidance.execute(p_lp_base, num_steps=5)
    g_lp = comfy.samplers.CFGGuider(p_lp)
    g_lp.set_conds(pos, neg)
    g_lp.set_cfg(2.5)
    out_lp = g_lp.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=None, disable_pbar=True, seed=7)

    torch.testing.assert_close(out_lp, out_plain)
    assert len(p_lp_base.model.diffusion_model.calls) == len(p_plain.model.diffusion_model.calls)


def test_rectified_flow_const_inpainting_and_pure_noise_skip():
    torch.manual_seed(42)
    # 2x2 quadrant sheet: top-left quadrant [0:4, 0:4] is known (= 2.0), remaining 3 quadrants inpainted
    latent_image = torch.zeros(1, 4, 8, 8)
    latent_image[:, :, :4, :4] = 2.0
    denoise_mask = torch.ones(1, 1, 8, 8)
    denoise_mask[:, :, :4, :4] = 0.0
    noise = torch.randn(1, 4, 8, 8)
    # Schedule starts at exact sigma = 1.0 (as in Flux2Scheduler, QwenImage21, krea2_raw_sigmas)
    sigmas = torch.linspace(1.0, 0.0, 9)
    pos, neg = _make_cond(0.0), _make_cond(0.0)
    sampler = comfy.samplers.ksampler("euler")

    # Baseline: num_steps=0 (pure 1-step replacement, no Langevin thinking)
    p0_base = _make_patcher(custom_sampling=lambda cfg: comfy.model_sampling.ModelSamplingFluxDynamicShift(
        types.SimpleNamespace(sampling_settings={
            "shift": 0.69, "base_shift": 0.5, "max_shift": 0.9,
            "base_image_seq_len": 256, "max_image_seq_len": 8192, "shift_terminal": 0.02,
        })
    ))
    (p0,) = LanpaintGuidance.execute(p0_base, num_steps=0, lambda_scale=6.0)
    g0 = comfy.samplers.CFGGuider(p0)
    g0.set_conds(pos, neg)
    g0.set_cfg(1.0)
    out_0 = g0.sample(noise.clone(), latent_image.clone(), sampler, sigmas, denoise_mask=denoise_mask, disable_pbar=True, seed=42)

    # LanPaint: num_steps=6, min_step_frac=0.0 (constant 6 inner steps except sigma=1.0 and final step)
    p6_base = _make_patcher(custom_sampling=lambda cfg: comfy.model_sampling.ModelSamplingFluxDynamicShift(
        types.SimpleNamespace(sampling_settings={
            "shift": 0.69, "base_shift": 0.5, "max_shift": 0.9,
            "base_image_seq_len": 256, "max_image_seq_len": 8192, "shift_terminal": 0.02,
        })
    ))
    (p6,) = LanpaintGuidance.execute(p6_base, num_steps=6, lambda_scale=6.0, step_size=0.25, min_step_frac=0.0, early_stop_steps=1)
    g6 = comfy.samplers.CFGGuider(p6)
    g6.set_conds(pos, neg)
    g6.set_cfg(1.0)
    out_6 = g6.sample(noise.clone(), latent_image.clone(), sampler, sigmas, denoise_mask=denoise_mask, disable_pbar=True, seed=42)

    assert torch.isfinite(out_6).all()
    # Known top-left quadrant must equal latent_image (= 2.0)
    torch.testing.assert_close(out_6[:, :, :4, :4], latent_image[:, :, :4, :4])

    # Verify sigma = 1.0 pure-noise skip: only 1 forward call at t == 1.0 (not 1 + 6 = 7 calls!)
    t1_calls = [c for c in p6_base.model.diffusion_model.calls if torch.isclose(c["t"][0], torch.tensor(1.0))]
    assert len(t1_calls) == 1
    # And cfg=1.0 image_first only runs batch=1 per forward call
    assert all(c["batch"] == 1 for c in p6_base.model.diffusion_model.calls)

    # Verify x.copy_() propagated Langevin equilibration into sample_euler: inpainted quadrants move closer to known anchor
    inpaint_slice = out_6[:, :, 4:, 4:]
    inpaint_slice_0 = out_0[:, :, 4:, 4:]
    assert not torch.allclose(inpaint_slice, inpaint_slice_0)
    assert float(inpaint_slice.mean().item()) > float(inpaint_slice_0.mean().item())


@pytest.mark.parametrize(
    "model_type,sampling_settings,sampler_name",
    [
        (comfy.model_base.ModelType.EPS, {}, "euler"),
        (comfy.model_base.ModelType.EDM, {"sigma_min": 0.02, "sigma_max": 10.0, "sigma_data": 0.5}, "heun"),
    ],
)
def test_eps_and_edm_sigma_data_schedules(model_type, sampling_settings, sampler_name):
    torch.manual_seed(11)
    patcher = _make_patcher(model_type=model_type, sampling_settings=sampling_settings)
    (patched,) = LanpaintGuidance.execute(patcher, num_steps=3, lambda_scale=4.0, step_size=0.2)

    latent_image = torch.ones(1, 4, 8, 8) * 0.5
    mask = torch.zeros(8, 8)
    mask[:, 4:] = 1.0
    noise = torch.randn(1, 4, 8, 8)
    ms = patcher.get_model_object("model_sampling")
    sigmas = comfy.samplers.calculate_sigmas(ms, "karras", 6)

    guider = comfy.samplers.CFGGuider(patched)
    guider.set_conds(_make_cond(0.2), _make_cond(-0.1))
    guider.set_cfg(3.0)
    out = guider.sample(noise, latent_image, comfy.samplers.ksampler(sampler_name), sigmas, denoise_mask=mask, disable_pbar=True, seed=11)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :, :, :4], latent_image[:, :, :, :4], atol=1e-5, rtol=1e-5)


def test_prompt_modes_and_guider_variants():
    torch.manual_seed(19)
    noise = torch.randn(1, 4, 8, 8)
    latent = torch.ones(1, 4, 8, 8) * 1.2
    mask = torch.zeros(1, 1, 8, 8)
    mask[:, :, 4:, :] = 1.0
    sigmas = torch.tensor([0.8, 0.4, 0.0])
    pos, neg = _make_cond(0.5), _make_cond(-0.5)
    sampler = comfy.samplers.ksampler("euler")

    # 1. prompt_first at cfg=1.0 on CFGGuider must evaluate [cond, uncond] in 1 batched call (batch == 2) during inner steps
    p_pf_base = _make_patcher()
    (p_pf,) = LanpaintGuidance.execute(p_pf_base, num_steps=2, prompt_mode="prompt_first", early_stop_steps=0)
    g_pf = comfy.samplers.CFGGuider(p_pf)
    g_pf.set_conds(pos, neg)
    g_pf.set_cfg(1.0)
    out_pf = g_pf.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=mask, disable_pbar=True, seed=19)
    assert torch.isfinite(out_pf).all()
    batches = [c["batch"] for c in p_pf_base.model.diffusion_model.calls]
    assert 2 in batches  # inner score_model ran cond + uncond in a single batch=2 call

    # 2. BasicGuider (no negative conditioning) with prompt_first must not corrupt with zero uncond
    p_bg_base = _make_patcher()
    (p_bg,) = LanpaintGuidance.execute(p_bg_base, num_steps=2, prompt_mode="prompt_first", early_stop_steps=0)
    g_bg = Guider_Basic(p_bg)
    g_bg.set_conds(pos)
    out_bg = g_bg.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=mask, disable_pbar=True, seed=19)
    assert torch.isfinite(out_bg).all()
    assert all(c["batch"] == 1 for c in p_bg_base.model.diffusion_model.calls)

    # 3. DualModelGuider + CFGOverride (Ideogram 4 pattern) with custom cfg_big
    p_pos_base = _make_patcher()
    p_neg_base = _make_patcher()
    (p_pos,) = LanpaintGuidance.execute(p_pos_base, num_steps=2, prompt_mode="custom", cfg_big=1.5, early_stop_steps=0)
    (p_pos,) = CFGOverride.execute(p_pos, cfg=2.0, start_percent=0.0, end_percent=1.0, last_steps=1)
    g_dual = Guider_DualModel(p_pos, p_neg_base)
    g_dual.set_conds(pos, neg)
    g_dual.set_cfg(4.0)
    out_dual = g_dual.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=mask, disable_pbar=True, seed=19)
    assert torch.isfinite(out_dual).all()
    assert len(p_neg_base.model.diffusion_model.calls) > 0
    torch.testing.assert_close(out_dual[:, :, :4, :], latent[:, :, :4, :])


def test_flux3_flow_map_tangent_vs_secant_sigmas():
    torch.manual_seed(5)
    p_base = _make_patcher(flow_map=True)
    (patched,) = LanpaintGuidance.execute(p_base, num_steps=2, min_step_frac=0.0, early_stop_steps=0)

    noise = torch.randn(1, 4, 8, 8)
    latent = torch.zeros(1, 4, 8, 8)
    mask = torch.zeros(1, 1, 8, 8)
    mask[:, :, :, 4:] = 1.0
    sigmas = torch.tensor([0.75, 0.25, 0.0])

    guider = comfy.samplers.CFGGuider(patched)
    guider.set_conds(_make_cond(0.1), _make_cond(0.0))
    guider.set_cfg(1.0)
    out = guider.sample(noise, latent, comfy.samplers.ksampler("euler"), sigmas, denoise_mask=mask, disable_pbar=True, seed=5)
    assert torch.isfinite(out).all()

    # Step 0 (t=0.75): 2 inner calls with diagonal [0.75, 0.75] + 1 outer call with full [0.75, 0.25, 0.0]
    calls = p_base.model.diffusion_model.calls
    assert len(calls) == 6  # 2 outer steps * (2 inner + 1 outer)
    torch.testing.assert_close(calls[0]["sample_sigmas"], torch.tensor([0.75, 0.75]))
    torch.testing.assert_close(calls[1]["sample_sigmas"], torch.tensor([0.75, 0.75]))
    torch.testing.assert_close(calls[2]["sample_sigmas"], sigmas)
    torch.testing.assert_close(calls[3]["sample_sigmas"], torch.tensor([0.25, 0.25]))
    torch.testing.assert_close(calls[5]["sample_sigmas"], sigmas)


def test_per_token_timestep_mask_isolation_vs_concat_inpaint():
    noise = torch.randn(1, 4, 8, 8)
    latent = torch.zeros(1, 4, 8, 8)
    mask = torch.ones(1, 1, 8, 8)
    mask[:, :, :4, :4] = 0.0
    sigmas = torch.tensor([0.6, 0.0])
    pos, neg = _make_cond(0.0), _make_cond(0.0)
    sampler = comfy.samplers.ksampler("euler")

    # Non-concat model (like WAN22 / LTXV / MiniMaxH3 / Flux3 / Krea2 / Qwen21): extra_conds gets denoise_mask=None
    p_non_concat = _make_patcher()
    (p_nc_wrapped,) = LanpaintGuidance.execute(p_non_concat, num_steps=1)
    g_nc = comfy.samplers.CFGGuider(p_nc_wrapped)
    g_nc.set_conds(pos, neg)
    g_nc.set_cfg(1.0)
    g_nc.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=mask, disable_pbar=True, seed=1)
    assert all(m is None for m in p_non_concat.model.recorded_denoise_masks)

    # Channel-concat inpaint model: extra_conds still receives denoise_mask
    p_concat = _make_patcher(model_type=comfy.model_base.ModelType.EPS)
    p_concat.model.set_inpaint()
    # Adjust c_concat handling by clearing concat_cond output after recording so dummy 4ch net runs
    p_concat.model.concat_cond = lambda **kw: None
    (p_c_wrapped,) = LanpaintGuidance.execute(p_concat, num_steps=1)
    g_c = comfy.samplers.CFGGuider(p_c_wrapped)
    g_c.set_conds(pos, neg)
    g_c.set_cfg(1.0)
    g_c.sample(noise.clone(), latent.clone(), sampler, sigmas, denoise_mask=mask, disable_pbar=True, seed=1)
    assert all(m is not None for m in p_concat.model.recorded_denoise_masks)


def test_2x2_quadrant_mask_nearest_exact_and_convergence_early_stop():
    # 1024x1024 2x2 pixel-art sprite-sheet mask -> 64x64 latent (16x VAE like Qwen 2.1 / Flux 3)
    sheet_mask = torch.ones(1, 1024, 1024)
    sheet_mask[:, :512, :512] = 0.0  # Q0 known
    sheet_mask[:, 512:, :512] = 0.0  # Q2 known (2-keyframe inbetweening)
    reshaped = _reshape_mask_nearest(sheet_mask, (1, 64, 64, 64), torch.device("cpu"))
    assert reshaped.shape == (1, 64, 64, 64)
    assert set(reshaped.unique().tolist()) == {0.0, 1.0}
    assert float(reshaped[:, :, :32, :32].max().item()) == 0.0
    assert float(reshaped[:, :, 32:, :32].max().item()) == 0.0
    assert float(reshaped[:, :, :32, 32:].min().item()) == 1.0
    assert float(reshaped[:, :, 32:, 32:].min().item()) == 1.0

    # Node mask override + DifferentialDiffusion + convergence_threshold early-stop
    torch.manual_seed(99)
    p_base = _make_patcher()
    p_base.model.diffusion_model.coupling = 0.0
    # Make denoiser return constant x0 = 0 so consecutive inner x0 MSE == 0 -> triggers early stop after 3 inner evals
    p_base.model.diffusion_model.forward = lambda xc, t, context=None, transformer_options=None, **kw: (
        p_base.model.diffusion_model.calls.append({"t": t.clone()}) or (xc / t.view(-1, 1, 1, 1).clamp(min=1e-4))
    )
    pixel_mask_64 = torch.ones(1, 64, 64)
    pixel_mask_64[:, :32, :32] = 0.0

    (patched,) = LanpaintGuidance.execute(
        p_base,
        num_steps=10,
        mask=pixel_mask_64,
        min_step_frac=0.0,
        early_stop_steps=0,
        convergence_threshold=1e-4,
    )
    (patched,) = DifferentialDiffusion.execute(patched, strength=1.0)

    guider = comfy.samplers.CFGGuider(patched)
    guider.set_conds(_make_cond(0.0), _make_cond(0.0))
    guider.set_cfg(1.0)
    out = guider.sample(
        torch.randn(1, 4, 8, 8),
        torch.ones(1, 4, 8, 8),
        comfy.samplers.ksampler("euler"),
        torch.tensor([0.5, 0.0]),
        denoise_mask=None,  # mask comes directly from LanpaintGuidance(mask=...)!
        disable_pbar=True,
        seed=99,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[:, :, :4, :4], torch.ones(1, 4, 4, 4))
    # With num_steps=10, early stop after 2 consecutive zero-diff checks stops at step k=2 (3 inner + 1 outer = 4 calls < 11)
    assert len(p_base.model.diffusion_model.calls) == 4


def test_sampler_custom_advanced_end_to_end():
    patcher = _make_patcher()
    (patched_model,) = LanpaintGuidance.execute(patcher, num_steps=3, lambda_scale=5.0, step_size=0.2)
    (guider,) = CFGGuiderNode.execute(patched_model, _make_cond(0.25), _make_cond(0.0), 3.5)
    (sampler,) = KSamplerSelect.execute("euler")
    (noise,) = RandomNoise.execute(1234)
    sigmas = torch.linspace(1.0, 0.0, 5)

    samples = torch.zeros(1, 4, 8, 8)
    samples[:, :, :4, :4] = 1.5
    noise_mask = torch.ones(1, 8, 8)
    noise_mask[:, :4, :4] = 0.0
    latent_in = {"samples": samples, "noise_mask": noise_mask}

    out_latent, out_denoised = SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, latent_in)
    assert torch.isfinite(out_latent["samples"]).all()
    assert torch.isfinite(out_denoised["samples"]).all()
    torch.testing.assert_close(out_latent["samples"][:, :, :4, :4], samples[:, :, :4, :4])

