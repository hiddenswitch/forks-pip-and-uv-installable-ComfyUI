import pytest
import torch

from comfy.lora import load_lora


@pytest.mark.parametrize("scale_key", ["magnitude", "dora_scale"])
@pytest.mark.parametrize("shape", [(3, 2), (3, 2, 2, 2)])
def test_output_channel_dora(scale_key, shape, caplog):
    base = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
    down = torch.ones(1, *shape[1:])
    up = torch.tensor([[1.], [2.], [3.]])
    magnitudes = torch.tensor([3., 1., 2.])
    scale = magnitudes.reshape(-1, *[1] * (base.ndim - 1))
    lora = {
        "layer.lora_A.weight": down,
        "layer.lora_B.weight": up,
        "layer.alpha": torch.tensor(2.),
        f"layer.{scale_key}": magnitudes if scale_key == "magnitude" else scale,
    }
    patch = load_lora(lora, {"layer": "layer.weight"})["layer.weight"]
    assert "keys not loaded" not in caplog.text
    merged = base.flatten(1) + 2 * up @ down.flatten(1)
    expected = torch.nn.functional.normalize(merged, dim=1).reshape(shape) * scale
    actual = patch.calculate_weight(base.clone(), "layer.weight", 0.5, 1., None, lambda x: x)
    torch.testing.assert_close(actual, base.lerp(expected, 0.5))
