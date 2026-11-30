from __future__ import annotations

import math
from typing import NamedTuple
from typing_extensions import override

import torch
import torch.nn.functional as F

import comfy.model_base
import comfy.model_patcher
import comfy.model_sampling
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.samplers
import comfy.utils
from comfy_api.latest import ComfyExtension, io


LANPAINT_WRAPPER_KEY = "lanpaint"
LANPAINT_STATE_KEY = "_lanpaint_state"


class LanpaintConfig(NamedTuple):
    num_steps: int
    lambda_scale: float
    step_size: float
    prompt_mode: str
    cfg_big: float
    beta: float
    min_step_frac: float
    early_stop_steps: int
    convergence_threshold: float


def _expand_to(tensor: torch.Tensor, ndim: int) -> torch.Tensor:
    if tensor.ndim == 0:
        return tensor.view((1,) * ndim)
    while tensor.ndim < ndim:
        tensor = tensor.unsqueeze(-1)
    return tensor


def _reshape_mask_nearest(input_mask: torch.Tensor, target_shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    spatial_dims = len(target_shape) - 2
    m = input_mask.to(device=device, dtype=torch.float32)

    if spatial_dims == 2:
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(1)
        else:
            m = m.reshape(-1, 1, m.shape[-2], m.shape[-1])
    elif spatial_dims == 3:
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(0).unsqueeze(1)
        elif m.ndim == 4:
            if m.shape[1] == 1 and target_shape[0] == 1 and m.shape[0] > 1:
                m = m.permute(1, 0, 2, 3).unsqueeze(0)
            else:
                m = m.unsqueeze(1)
    elif spatial_dims == 1:
        if m.ndim == 1:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 2:
            m = m.unsqueeze(1)
        else:
            m = m.reshape(-1, 1, m.shape[-1])
    else:
        raise ValueError(f"Unsupported latent spatial_dims={spatial_dims} for shape {target_shape}")

    if tuple(m.shape[2:]) != tuple(target_shape[2:]):
        m = F.interpolate(m, size=target_shape[2:], mode="nearest-exact")

    if m.shape[1] < target_shape[1]:
        m = m.expand((-1, target_shape[1]) + (-1,) * spatial_dims).contiguous()
    elif m.shape[1] > target_shape[1]:
        m = m[:, :target_shape[1]]

    return comfy.utils.repeat_to_batch_size(m, target_shape[0])


def _prepare_override_mask(mask: torch.Tensor, latent_shapes: list[tuple[int, ...]], device: torch.device) -> torch.Tensor:
    if getattr(mask, "is_nested", False):
        raw_masks = list(mask.unbind())[:len(latent_shapes)]
    else:
        raw_masks = [mask]

    while len(raw_masks) < len(latent_shapes):
        raw_masks.append(torch.ones(latent_shapes[len(raw_masks)], device=device, dtype=torch.float32))

    prepared = [_reshape_mask_nearest(raw_masks[i], tuple(latent_shapes[i]), device) for i in range(len(latent_shapes))]
    if len(prepared) > 1:
        packed, _ = comfy.utils.pack_latents(prepared)
        return packed.float()
    return prepared[0].float()


def _uses_concat_inpaint_mask(real_model: object) -> bool:
    if len(getattr(real_model, "concat_keys", ())) > 0:
        return True
    if isinstance(real_model, comfy.model_base.Flux):
        unet_cfg = getattr(getattr(real_model, "model_config", None), "unet_config", None) or {}
        out_ch = unet_cfg.get("out_channels")
        if out_ch is None:
            return False
        diff_model = getattr(real_model, "diffusion_model", None)
        img_in = getattr(diff_model, "img_in", None)
        patch_size = getattr(diff_model, "patch_size", None)
        if img_in is not None and hasattr(img_in, "weight") and patch_size:
            in_ch = img_in.weight.shape[1] // (patch_size * patch_size)
        else:
            in_ch = unet_cfg.get("in_channels", out_ch)
        return in_ch > out_ch * 2
    return False


def _boundary_ring_weight(known_mask: torch.Tensor, inpaint_weight: torch.Tensor) -> torch.Tensor | None:
    if known_mask.ndim != 4:
        return None
    known = known_mask > 0.5
    neighbor = torch.zeros_like(known)
    neighbor[:, :, 1:, :] |= known[:, :, :-1, :]
    neighbor[:, :, :-1, :] |= known[:, :, 1:, :]
    neighbor[:, :, :, 1:] |= known[:, :, :, :-1]
    neighbor[:, :, :, :-1] |= known[:, :, :, 1:]
    return ((~known) & neighbor).float() * inpaint_weight


def _weighted_mse(a: torch.Tensor, b: torch.Tensor, weight: torch.Tensor) -> float:
    diff_sq = (a - b) ** 2
    denom = float(torch.sum(weight).item()) + 1e-12
    return float(torch.sum(diff_sq * weight).item()) / denom


def _ou_advance(x_t: torch.Tensor, dt: torch.Tensor, A: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    a_dt = A * dt
    exp_neg = torch.exp(-a_dt)
    small = torch.abs(A) < 1e-8
    safe_a = torch.where(small, torch.ones_like(A), A)
    k1 = torch.where(small, dt, (-torch.expm1(-a_dt)) / safe_a)
    k2 = torch.where(small, dt, (-torch.expm1(-2.0 * a_dt)) / (2.0 * safe_a))
    mean = exp_neg * x_t + k1 * C
    std = torch.sqrt(torch.clamp(2.0 * k2, min=0.0))
    return mean + torch.randn_like(x_t) * std


class LanpaintGuiderAdapter:
    """Per-run guider proxy passed to KSAMPLER with denoise_mask=None so KSamplerX0Inpaint
    passes the outer solver's state tensor through without local rebinding."""

    def __init__(
        self,
        guider: comfy.samplers.CFGGuider,
        sigmas: torch.Tensor,
        latent_image: torch.Tensor,
        inpaint_noise: torch.Tensor,
        denoise_mask: torch.Tensor,
        config: LanpaintConfig,
    ):
        self.guider = guider
        self.inner_model = guider.inner_model
        self.model_patcher = guider.model_patcher
        self.sigmas = sigmas
        self.latent_image = latent_image
        self.inpaint_noise = inpaint_noise
        self.denoise_mask = denoise_mask
        self.config = config

    @property
    def cfg(self):
        return self.guider.cfg

    @property
    def conds(self):
        return self.guider.conds

    @property
    def model_options(self):
        return self.guider.model_options

    def _has_negative_cond(self) -> bool:
        conds = getattr(self.guider, "conds", None)
        if isinstance(conds, dict) and conds.get("negative") is not None:
            return True
        return getattr(self.guider, "_uncond_conds", None) is not None

    def _predict_dual(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        model_options: dict,
        seed: int | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        diff_model = getattr(self.inner_model, "diffusion_model", None)
        has_flow_map = bool(getattr(diff_model, "flow_map", False))

        need_custom_opts = has_flow_map or cfg.prompt_mode != "image_first"
        if not need_custom_opts:
            out = self.guider(x, sigma, model_options=model_options, seed=seed)
            return out, out

        call_opts = model_options.copy()
        if has_flow_map:
            topts = call_opts.get("transformer_options", {}).copy()
            ms = self.inner_model.model_sampling
            topts["sample_sigmas"] = ms.timestep(sigma[:1]).repeat(2)
            call_opts["transformer_options"] = topts

        if cfg.prompt_mode == "image_first" or not self._has_negative_cond():
            out = self.guider(x, sigma, model_options=call_opts, seed=seed)
            return out, out

        target_cfg_big = -0.5 if cfg.prompt_mode == "prompt_first" else cfg.cfg_big
        big_holder: list[torch.Tensor | None] = [None]

        def capture_big(args: dict) -> torch.Tensor:
            denoised = args["denoised"]
            if args.get("uncond") is not None and args.get("uncond_denoised") is not None:
                cond_d = args["cond_denoised"]
                uncond_d = args["uncond_denoised"]
                big_holder[0] = uncond_d + (cond_d - uncond_d) * target_cfg_big
            else:
                big_holder[0] = denoised
            return denoised

        call_opts = comfy.model_patcher.set_model_options_post_cfg_function(
            call_opts, capture_big, disable_cfg1_optimization=True
        )
        out = self.guider(x, sigma, model_options=call_opts, seed=seed)
        out_big = big_holder[0] if big_holder[0] is not None else out
        return out, out_big

    def _effective_inner_steps(self, sigma_val: float, one_minus_abt_val: float) -> int:
        n_eff = self.config.num_steps
        if n_eff <= 0:
            return 0
        total_steps = len(self.sigmas) - 1
        if total_steps > 0 and self.config.early_stop_steps > 0:
            cur_idx = int(torch.argmin(torch.abs(self.sigmas - sigma_val)).item())
            if total_steps - cur_idx <= self.config.early_stop_steps:
                return 0
        min_frac = self.config.min_step_frac
        if min_frac > 0.0 and one_minus_abt_val < min_frac:
            n_eff = max(0, round(n_eff * one_minus_abt_val / min_frac))
        return n_eff

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor, model_options: dict = {}, seed: int | None = None, **kwargs):
        mask = self.denoise_mask
        if tuple(mask.shape) != tuple(x.shape):
            mask = _reshape_mask_nearest(mask, tuple(x.shape), x.device)
        else:
            mask = mask.to(device=x.device, dtype=torch.float32)

        if "denoise_mask_function" in model_options:
            mask = model_options["denoise_mask_function"](
                sigma, mask, extra_options={"model": self.guider, "sigmas": self.sigmas}
            )

        inpaint_mask = (mask > 0.5).to(dtype=x.dtype)
        known_mask = 1.0 - inpaint_mask

        noise = self.inpaint_noise
        if tuple(noise.shape) != tuple(x.shape):
            noise = comfy.utils.common_upscale(noise, x.shape[-1], x.shape[-2], "nearest-exact", "disabled")
        noise = noise.to(device=x.device, dtype=x.dtype)
        if float(torch.mean(torch.abs(noise)).item()) < 1e-8:
            noise = torch.randn_like(x)

        y = self.latent_image.to(device=x.device, dtype=x.dtype)
        ms = self.inner_model.model_sampling
        is_rf = isinstance(ms, comfy.model_sampling.CONST)
        sigma_val = float(sigma.flatten()[0].item())

        if sigma_val <= 1e-7:
            out = self.guider(x, sigma, model_options=model_options, seed=seed)
            return out * inpaint_mask + y * known_mask

        known_noisy = ms.noise_scaling(sigma, noise, y).to(dtype=x.dtype)
        x_work = x * inpaint_mask + known_noisy * known_mask

        if is_rf and sigma_val >= 1.0 - 1e-5:
            x.copy_(x_work)
            out = self.guider(x_work, sigma, model_options=model_options, seed=seed)
            return out * inpaint_mask + y * known_mask

        if is_rf:
            data_scale = 1.0
            noise_scale = float(getattr(ms, "noise_scale", 1.0))
            t = _expand_to(sigma.float().clamp(1e-6, 1.0 - 1e-6), x.ndim)
            one_minus_t = 1.0 - t
            scaled_t = noise_scale * t
            denom_sq = one_minus_t * one_minus_t + scaled_t * scaled_t
            scale_factor = torch.sqrt(denom_sq)
            abt = (one_minus_t * one_minus_t) / denom_sq
            one_minus_abt = ((scaled_t * scaled_t) / denom_sq).clamp(min=1e-8)
        else:
            sigma_data = float(getattr(ms, "sigma_data", 1.0))
            data_scale = sigma_data
            sig = _expand_to(sigma.float().clamp(min=1e-6), x.ndim)
            sd_sq = sigma_data * sigma_data
            denom_sq = sig * sig + sd_sq
            scale_factor = torch.sqrt(denom_sq)
            abt = sd_sq / denom_sq
            one_minus_abt = ((sig * sig) / denom_sq).clamp(min=1e-8)

        rem_noise_val = float(one_minus_abt.mean().item())
        n_eff = self._effective_inner_steps(sigma_val, rem_noise_val)

        if n_eff > 0 and float(inpaint_mask.sum().item()) > 0.0:
            cfg = self.config
            lamb = cfg.lambda_scale
            inpaint_f = inpaint_mask.float()
            known_f = known_mask.float()
            inv_data_scale = 1.0 / data_scale
            y_f = y.float() * inv_data_scale
            sqrt_abt = torch.sqrt(abt)

            step_scale = one_minus_abt.clamp(min=cfg.min_step_frac) if cfg.min_step_frac > 0.0 else one_minus_abt
            dtx = cfg.step_size * step_scale
            dty = dtx * cfg.beta
            dt = dtx * inpaint_f + dty * known_f

            if float(dt.mean().item()) > 0.0:
                A = (inpaint_f + (1.0 + lamb) * known_f) / one_minus_abt
                x_t = x_work.float() / scale_factor

                abt_val = float(abt.mean().item())
                thresh_eff = cfg.convergence_threshold * max(0.0, min(1.0, 4.0 * abt_val * (1.0 - abt_val)))
                use_early_stop = thresh_eff > 0.0
                ring_w = _boundary_ring_weight(known_f, inpaint_f) if use_early_stop else None
                prev_x0: torch.Tensor | None = None
                anchor_x0: torch.Tensor | None = None
                stable_count = 0

                def eval_c(cur_x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    cur_x = (cur_x_t * scale_factor).to(dtype=x.dtype)
                    x0_pred, x0_big = self._predict_dual(cur_x, sigma, model_options, seed)
                    x0_f = x0_pred.float() * inv_data_scale
                    x0_big_f = x0_big.float() * inv_data_scale
                    x0_target = x0_f * inpaint_f + ((1.0 + lamb) * y_f - lamb * x0_big_f) * known_f
                    c_val = (sqrt_abt * x0_target - cur_x_t) / one_minus_abt + A * cur_x_t
                    return c_val, x0_target

                c_prev: torch.Tensor | None = None
                for _ in range(n_eff):
                    if c_prev is None:
                        c_cur, x0_cur = eval_c(x_t)
                        x_t = _ou_advance(x_t, dt, A, c_cur)
                    else:
                        x_t = _ou_advance(x_t, 0.5 * dt, A, c_prev)
                        c_cur, x0_cur = eval_c(x_t)
                        x_t = x_t + (c_cur - c_prev) * dt
                        x_t = _ou_advance(x_t, 0.5 * dt, A, c_cur)
                    c_prev = c_cur

                    if use_early_stop:
                        if prev_x0 is not None:
                            dist = _weighted_mse(x0_cur, prev_x0, inpaint_f)
                            if ring_w is not None and float(ring_w.sum().item()) > 0.0:
                                dist = max(dist, _weighted_mse(x0_cur, prev_x0, ring_w))
                            if dist <= thresh_eff:
                                if anchor_x0 is None:
                                    anchor_x0 = x0_cur.detach()
                                else:
                                    drift = _weighted_mse(x0_cur, anchor_x0, inpaint_f)
                                    if ring_w is not None and float(ring_w.sum().item()) > 0.0:
                                        drift = max(drift, _weighted_mse(x0_cur, anchor_x0, ring_w))
                                    dist = max(dist, drift)
                            if dist <= thresh_eff:
                                stable_count += 1
                                if stable_count >= 2:
                                    break
                            else:
                                stable_count = 0
                                anchor_x0 = None
                        prev_x0 = x0_cur.detach()

                x_work = (x_t * scale_factor).to(dtype=x.dtype)

        x.copy_(x_work)
        out = self.guider(x_work, sigma, model_options=model_options, seed=seed)
        return out * inpaint_mask + y * known_mask


class LanpaintGuidance(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="LanpaintGuidance",
            display_name="LanPaint Guidance",
            category="advanced/guidance",
            search_aliases=["lanpaint", "langevin inpaint", "training-free inpaint"],
            description=(
                "Training-free Langevin dynamics inpainting guidance. Works with SamplerCustomAdvanced, "
                "CFGGuider, BasicGuider, DualModelGuider, and KSampler across Rectified Flow and EPS/V-Pred models."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Int.Input(
                    "num_steps",
                    default=5,
                    min=0,
                    max=100,
                    tooltip="Inner Langevin thinking iterations per denoising step.",
                ),
                io.Float.Input(
                    "lambda_scale",
                    default=5.0,
                    min=0.0,
                    max=50.0,
                    step=0.1,
                    round=0.01,
                    tooltip="Bidirectional guidance strength locking inpainted regions to known context.",
                ),
                io.Float.Input(
                    "step_size",
                    default=0.2,
                    min=0.001,
                    max=1.0,
                    step=0.01,
                    round=0.001,
                    tooltip="Langevin inner-loop step size.",
                ),
                io.Combo.Input(
                    "prompt_mode",
                    options=["image_first", "prompt_first", "custom"],
                    default="image_first",
                    tooltip="image_first: BIG uses guider CFG (context lock); prompt_first: BIG uses -0.5 (pose/prompt adherence); custom: uses cfg_big.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional inpainting mask (1 = inpaint, 0 = keep), resized with nearest-exact. If omitted, reads noise_mask from LATENT.",
                ),
                io.Float.Input(
                    "cfg_big",
                    default=-0.5,
                    min=-20.0,
                    max=100.0,
                    step=0.1,
                    round=0.01,
                    advanced=True,
                    tooltip="Custom BIG CFG scale used when prompt_mode is 'custom'.",
                ),
                io.Float.Input(
                    "beta",
                    default=1.0,
                    min=0.0,
                    max=5.0,
                    step=0.05,
                    round=0.01,
                    advanced=True,
                    tooltip="Step-size ratio on known vs. inpainted regions.",
                ),
                io.Float.Input(
                    "min_step_frac",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    round=0.01,
                    advanced=True,
                    tooltip="1.0 = fast schedule (ramps inner steps down as noise shrinks); 0.0 = run full num_steps at every step.",
                ),
                io.Int.Input(
                    "early_stop_steps",
                    default=1,
                    min=0,
                    max=50,
                    advanced=True,
                    tooltip="Skip inner Langevin steps on the final N outer denoising steps.",
                ),
                io.Float.Input(
                    "convergence_threshold",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.0001,
                    round=False,
                    advanced=True,
                    tooltip="Per-step x0 MSE early-stop threshold (0.0 disables).",
                ),
            ],
            outputs=[io.Model.Output(display_name="patched_model")],
        )

    @classmethod
    def execute(
        cls,
        model,
        num_steps: int = 5,
        lambda_scale: float = 5.0,
        step_size: float = 0.2,
        prompt_mode: str = "image_first",
        mask: torch.Tensor | None = None,
        cfg_big: float = -0.5,
        beta: float = 1.0,
        min_step_frac: float = 1.0,
        early_stop_steps: int = 1,
        convergence_threshold: float = 0.0,
    ) -> io.NodeOutput:
        config = LanpaintConfig(
            num_steps=int(num_steps),
            lambda_scale=float(lambda_scale),
            step_size=float(step_size),
            prompt_mode=prompt_mode,
            cfg_big=float(cfg_big),
            beta=float(beta),
            min_step_frac=float(min_step_frac),
            early_stop_steps=int(early_stop_steps),
            convergence_threshold=float(convergence_threshold),
        )

        def outer_sample_wrapper(
            executor,
            noise,
            latent_image,
            sampler,
            sigmas,
            denoise_mask=None,
            callback=None,
            disable_pbar=False,
            seed=None,
            latent_shapes=None,
        ):
            guider = executor.class_obj
            device = guider.model_patcher.load_device
            shapes = latent_shapes if latent_shapes is not None else [tuple(latent_image.shape)]

            active_mask = denoise_mask
            if mask is not None:
                active_mask = _prepare_override_mask(mask, shapes, device)

            if active_mask is None:
                return executor(
                    noise,
                    latent_image,
                    sampler,
                    sigmas,
                    denoise_mask=None,
                    callback=callback,
                    disable_pbar=disable_pbar,
                    seed=seed,
                    latent_shapes=latent_shapes,
                )

            guider.model_options[LANPAINT_STATE_KEY] = {
                "mask": active_mask,
                "latent_shapes": shapes,
            }
            cond_mask = active_mask if _uses_concat_inpaint_mask(guider.model_patcher.model) else None
            try:
                return executor(
                    noise,
                    latent_image,
                    sampler,
                    sigmas,
                    denoise_mask=cond_mask,
                    callback=callback,
                    disable_pbar=disable_pbar,
                    seed=seed,
                    latent_shapes=latent_shapes,
                )
            finally:
                guider.model_options.pop(LANPAINT_STATE_KEY, None)

        def sampler_sample_wrapper(
            executor,
            model_wrap,
            sigmas,
            extra_args,
            callback,
            noise,
            latent_image=None,
            denoise_mask=None,
            disable_pbar=False,
        ):
            state = extra_args.get("model_options", {}).get(LANPAINT_STATE_KEY)
            active_mask = state["mask"] if isinstance(state, dict) else denoise_mask
            if active_mask is None or latent_image is None:
                return executor(
                    model_wrap,
                    sigmas,
                    extra_args,
                    callback,
                    noise,
                    latent_image,
                    denoise_mask,
                    disable_pbar,
                )

            sampler = executor.class_obj
            inpaint_opts = getattr(sampler, "inpaint_options", None) or {}
            if inpaint_opts.get("random", False):
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(extra_args.get("seed") or 41) + 1)
                inpaint_noise = torch.randn(noise.shape, generator=gen, device="cpu", dtype=noise.dtype).to(noise.device)
            else:
                inpaint_noise = noise.clone()

            mask_dev = active_mask.to(device=noise.device, dtype=torch.float32)
            if tuple(mask_dev.shape) != tuple(noise.shape):
                mask_dev = _reshape_mask_nearest(mask_dev, tuple(noise.shape), noise.device)

            max_denoise_fn = getattr(sampler, "max_denoise", None)
            is_max_denoise = bool(max_denoise_fn(model_wrap, sigmas)) if callable(max_denoise_fn) else False
            if is_max_denoise:
                bin_inpaint = (mask_dev > 0.5).to(dtype=latent_image.dtype)
                init_latent = latent_image * (1.0 - bin_inpaint)
            else:
                init_latent = latent_image

            adapter = LanpaintGuiderAdapter(
                guider=model_wrap,
                sigmas=sigmas,
                latent_image=latent_image,
                inpaint_noise=inpaint_noise,
                denoise_mask=mask_dev,
                config=config,
            )
            return executor(
                adapter,
                sigmas,
                extra_args,
                callback,
                noise,
                init_latent,
                None,
                disable_pbar,
            )

        m = model.clone()
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, LANPAINT_WRAPPER_KEY)
        m.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, LANPAINT_WRAPPER_KEY)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, LANPAINT_WRAPPER_KEY, outer_sample_wrapper)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, LANPAINT_WRAPPER_KEY, sampler_sample_wrapper)
        return io.NodeOutput(m)


class LanpaintExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            LanpaintGuidance,
        ]


async def comfy_entrypoint() -> LanpaintExtension:
    return LanpaintExtension()
