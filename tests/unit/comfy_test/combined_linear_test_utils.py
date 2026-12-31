import torch

import comfy.ops
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor


def assert_combined_declines(combined):
    x = torch.randn(2, 16)
    original = x.clone()
    assert combined.forward(x) is NotImplemented
    # An unsupported activation belongs to the model's fallback.
    assert comfy.ops.linear_input_act(combined, x, "model_owned_activation") is NotImplemented
    assert torch.equal(x, original)


class QuantizedProjections(torch.nn.Module):
    """Two combined projections and an optional standalone projection for packed GEMV."""

    def __init__(self, quant_format, *, standalone=False, **quantize):
        super().__init__()
        ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16)
        self.a = ops.Linear(512, 96, bias=False)
        self.b = ops.Linear(512, 160, bias=False)
        self.c = ops.Linear(512, 128, bias=False) if standalone else None
        layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
        for layer in self.children():
            weight = QuantizedTensor.from_float(
                torch.randn(layer.out_features, 512, dtype=torch.bfloat16) * 0.03,
                layout, convrot_groupsize=256, **quantize,
            )
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.quant_format = quant_format
            layer.layout_type = layout
            layer.comfy_gemv_optimized = True
        self.combined = comfy.ops.CombinedLinear((self.a, self.b))

    def get_dynamic_vram__units(self):
        return [self], []

    def forward(self, x):
        ab = self.combined.forward(x)
        if ab is NotImplemented:
            ab = torch.cat((self.a(x), self.b(x)), dim=-1)
        return ab if self.c is None else torch.cat((ab, self.c(x)), dim=-1)
