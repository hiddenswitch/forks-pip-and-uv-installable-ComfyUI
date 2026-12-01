import torch

from comfy import lora as comfy_lora
from comfy.weight_adapter.base import weight_decompose


def test_load_lora_accepts_ai_toolkit_magnitude_and_peft_dora():
    for key_suffix in ("dora_scale", "magnitude", "lora_magnitude_vector"):
        sd = {
            "diffusion_model.blocks.0.attn.wq.lora_A.weight": torch.randn(4, 16),
            "diffusion_model.blocks.0.attn.wq.lora_B.weight": torch.randn(8, 4),
            f"diffusion_model.blocks.0.attn.wq.{key_suffix}": torch.ones(8),
        }
        to_load = {"diffusion_model.blocks.0.attn.wq": "diffusion_model.blocks.0.attn.wq.weight"}
        patches = comfy_lora.load_lora(sd, to_load, log_missing=False)
        assert "diffusion_model.blocks.0.attn.wq.weight" in patches
        adapter = patches["diffusion_model.blocks.0.attn.wq.weight"]
        assert adapter.weights[4] is not None
        assert adapter.weights[4].shape == (8,)


def test_weight_decompose_1d_magnitude_normalizes_weight_calc():
    torch.manual_seed(0)
    w = torch.randn(8, 16, dtype=torch.float32)
    diff = torch.randn(8, 16, dtype=torch.float32) * 0.25
    mag = torch.rand(8, dtype=torch.float32) + 0.5  # 1-D [out] as exported by ai-toolkit

    # Reference DoRA Eq. 5: W' = m * (W + alpha * dW) / ||W + alpha * dW||_row
    alpha = 0.5
    w_calc = w + alpha * diff
    denom = w_calc.norm(dim=1, keepdim=True) + torch.finfo(w.dtype).eps
    expected = w_calc * (mag.unsqueeze(1) / denom)

    actual = weight_decompose(
        mag,
        w.clone(),
        diff.clone(),
        alpha=alpha,
        strength=1.0,
        intermediate_dtype=torch.float32,
        function=lambda x: x,
    )
    assert actual.shape == w.shape
    assert torch.allclose(actual, expected, atol=1e-6)
