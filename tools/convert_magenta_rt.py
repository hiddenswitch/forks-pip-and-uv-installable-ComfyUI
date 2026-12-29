# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from magenta-community/magenta-realtime-3 (1261f15) for
# ComfyUI model management, per-job sampling and offline aligned renders.

"""Convert the pinned Google Magenta RealTime 3 A2A checkpoint and SpectroStream encoder."""

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file
from tools.convert_stem_fission import verify
from comfy.ldm.magenta_rt.model import MRT3Config


def _attn_map(prefix, attn_name, mod_prefix):
    m = {}
    for a, b in (("query_projection", "q"), ("key_projection", "k"), ("value_projection", "v")):
        m[f"{prefix}/{attn_name}/attention/{a}/kernel"] = f"{mod_prefix}.{b}"
    m[f"{prefix}/{attn_name}/attention/sink_scalars"] = f"{mod_prefix}.sink_scalars"
    m[f"{prefix}/{attn_name}/output_projection/kernel"] = f"{mod_prefix}.o"
    m[f"{prefix}/{attn_name}/pre_norm/scale"] = f"{mod_prefix}.pre_norm.scale"
    m[f"{prefix}/{attn_name}/post_norm/scale"] = f"{mod_prefix}.post_norm.scale"
    return m


def _block_map(prefix, mod_prefix, cross):
    m = _attn_map(prefix, "self_attention", f"{mod_prefix}.self_attention")
    if cross:
        m.update(_attn_map(prefix, "cross_attention", f"{mod_prefix}.cross_attention"))
    for n in ("ffn_layer1", "ffn_layer2"):
        m[f"{prefix}/ffn/{n}/kernel"] = f"{mod_prefix}.ffn.{n}.kernel"
        m[f"{prefix}/ffn/{n}/bias"] = f"{mod_prefix}.ffn.{n}.bias"
    m[f"{prefix}/ffn/pre_norm/scale"] = f"{mod_prefix}.ffn.pre_norm.scale"
    m[f"{prefix}/ffn/post_norm/scale"] = f"{mod_prefix}.ffn.post_norm.scale"
    return m


def jax_key_map(cfg: MRT3Config = None):
    cfg = cfg or MRT3Config()
    p = "params/depthformer"
    m = {
        f"{p}/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding": "mulan_dequantizer",
        f"{p}/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/depth_input_adapter/kernel": "mulan_adapter.kernel",
        f"{p}/encoder/body/layers_1/branched_regular_embedder/regular_embedder/embedding": "regular_embedding",
        f"{p}/encoder/body/encoder_ln/scale": "encoder_ln.scale",
        f"{p}/encoder/body/encoder_ln/bias": "encoder_ln.bias",
        f"{p}/decoder/decoder_embedding/embedding/embedding": "embedding",
        f"{p}/decoder/depth_body/depth_input_adapter/kernel": "depth_input_adapter.kernel",
        f"{p}/decoder/depth_body/final_ln/scale": "final_ln.scale",
        f"{p}/decoder/depth_body/final_ln/bias": "final_ln.bias",
        f"{p}/decoder/depth_body/to_logits/kernel": "to_logits.kernel",
        f"{p}/decoder/depth_body/to_logits/bias": "to_logits.bias",
    }
    for i in range(cfg.encoder_layers):
        m.update(_block_map(f"{p}/encoder/body/transformer/x_layers_{i}", f"encoder_layers.{i}", False))
    for i in range(cfg.temporal_layers):
        m.update(_block_map(f"{p}/decoder/temporal_body/transformer/x_layers_{i}", f"temporal_layers.{i}", True))
    for i in range(cfg.depth_layers):
        m.update(_block_map(f"{p}/decoder/depth_body/transformer/x_layers_{i}", f"depth_layers.{i}", False))
    return m


def convert(source, destination):
    model = source / "checkpoints/mrt3_base.safetensors"
    encoder = source / "resources/spectrostream/encoder.safetensors"
    verify(model, "7cf961f6b16a21e51ed10832051a9a7f7147e0d869d54d16d040edb411ab1b96")
    verify(encoder, "f20c197ddcbb9cd43e1a97f9bee0d07d211f79966cd3862d9830a32885090f72")
    data = load_file(model)
    state = {}
    for key, name in jax_key_map().items():
        if name.startswith("depth_layers.") and name.endswith(".sink_scalars"):
            continue
        tensor = data[key]
        if name.endswith(".kernel"):
            name = name.removesuffix(".kernel") + ".weight"
            tensor = tensor.T
        elif name.endswith((".q", ".k", ".v", ".o")):
            tensor = tensor.flatten(1)
            if not name.endswith(".o"):
                tensor = tensor.T
            name += ".weight"
        state["model." + name] = tensor.contiguous()
    for prefix, group, weights in [
        ("params/encoder/", "encoder", load_file(encoder)),
        ("params/soundstream/decoder/", "decoder", data),
    ]:
        for k, v in weights.items():
            if k.startswith(prefix):
                state[group + ".w." + k.removeprefix(prefix).replace("/", "__")] = v
    state["encoder.quantizer"] = data["params/soundstream/quantizer/embedding"]
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / "magenta_rt3.safetensors", metadata={"magenta_rt": "3-a2a"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)
