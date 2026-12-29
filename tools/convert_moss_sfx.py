"""Convert OpenMOSS-Team/MOSS-SoundEffect-v2.0 for offline inference."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from tools.convert_stem_fission import verify

FILES = {
    "text_encoder/model-00001-of-00002.safetensors": "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
    "text_encoder/model-00002-of-00002.safetensors": "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
    "transformer/diffusion_pytorch_model.safetensors": "bda86e4d6730ff47cea47851d219880191e9d21d4d264b21a6ffe7cb2db9dfb0",
    "vae/vae_128d_48k.pth": "07e6139ff33bd21ba8a7a7f40ed24aab13ac0d100cd686f8a9f3e03dc5251cb1",
    "tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def wan_key(key):
    if key == "scale_shift_table":
        return "head.modulation"
    for src, dst in (
        ("attn1.", "self_attn."),
        ("attn2.", "cross_attn."),
        (".to_out.0.", ".o."),
        (".to_q.", ".q."),
        (".to_v.", ".v."),
        (".to_k.", ".k."),
        (".ffn.net.0.proj.", ".ffn.0."),
        (".ffn.net.2.", ".ffn.2."),
        (".norm2.", ".norm3."),
        (".scale_shift_table", ".modulation"),
        ("condition_embedder.text_embedder.", "text_embedding."),
        ("condition_embedder.time_embedder.", "time_embedding."),
        ("condition_embedder.time_proj.", "time_projection.1."),
        (".linear_1.", ".0."),
        (".linear_2.", ".2."),
        ("proj_out.", "head.head."),
    ):
        key = key.replace(src, dst)
    return key


def convert(source, destination):
    for name, digest in FILES.items():
        verify(source / name, digest)
    state = {}
    for name in FILES:
        if name.startswith("text_encoder/"):
            for key, value in load_file(source / name).items():
                if key.startswith("model."):
                    state["text." + key[6:]] = value.float()
    for key, value in load_file(source / "transformer/diffusion_pytorch_model.safetensors").items():
        dest = wan_key(key)
        if dest.endswith(".modulation"):
            value = value.reshape(1, -1, 1536)
        state["dit." + dest] = value.float()
    data = torch.load(source / "vae/vae_128d_48k.pth", map_location="cpu", weights_only=True)["state_dict"]
    for key, value in data.items():
        if not key.startswith(("decoder.model.", "post_quant_conv.")) or key.endswith("weight_g"):
            continue
        if key.endswith("weight_v"):
            value = torch._weight_norm(value, data[key[:-1] + "g"], 0)
            key = key[:-2]
        state["codec." + key.replace("decoder.model.", "decoder.")] = value.float()
    destination.mkdir(parents=True, exist_ok=True)
    save_file(
        state,
        destination / "moss_sfx_v2.safetensors",
        metadata={"moss_sfx": "2", "tokenizer": (source / "tokenizer/tokenizer.json").read_text(encoding="utf8")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)
