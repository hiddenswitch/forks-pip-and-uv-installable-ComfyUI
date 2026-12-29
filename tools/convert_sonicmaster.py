"""Convert SonicMaster with Stable Audio Open VAE and FLAN-T5 tokenizer."""

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from comfy.model_detection import convert_diffusers_mmdit
from tools.convert_stem_fission import verify


def vae_key(key):
    side, *parts, param = key.split(".")
    indices = []
    if parts[0] == "block":
        indices.append(int(parts[1]) + 1)
        if parts[2].startswith("res_unit"):
            indices.append(int(parts[2][-1]) + (1 if side == "decoder" else -1))
            indices.append(("snake1", "conv1", "snake2", "conv2").index(parts[3]))
        elif side == "encoder":
            indices.append({"snake1": 3, "conv1": 4}[parts[2]])
        else:
            indices.append({"snake1": 0, "conv_t1": 1}[parts[2]])
    else:
        indices.append({"conv1": 0, "snake1": 6, "conv2": 7}[parts[0]])
    suffix = {"weight_g": "parametrizations.weight.original0", "weight_v": "parametrizations.weight.original1"}.get(
        param, param
    )
    return side + "".join(f".layers.{i}" for i in indices) + "." + suffix


def convert(model, vae, tokenizer, destination):
    verify(model, "d6af20753f79824321b62a797780ff04ff277590804793f56bd83a2f3b7a5ed4")
    verify(vae, "2131cdb52020b2473707465449d8bdb4f6cca61c93150a947baca02bc58ffd7b")
    verify(tokenizer, "fe2ebbbbde2985be723e0ce18217853e4020c5e9d35bd07be2c27ab9d3ead57a")
    source = load_file(model)
    flux = {k[12:]: source.pop(k) for k in list(source) if k.startswith("transformer.")}
    state = convert_diffusers_mmdit(flux, output_prefix="flow.transformer.")
    if flux:
        raise ValueError(f"Unexpected transformer keys {list(flux)}")
    for key, value in source.items():
        if not key.startswith("text_encoder."):
            key = "flow." + key.replace("duration_emebdder.time_positional_embedding.", "duration.")
        state[key] = value
    for key, value in load_file(vae).items():
        state["vae." + vae_key(key)] = value.flatten() if key.endswith((".alpha", ".beta")) else value
    destination.mkdir(parents=True, exist_ok=True)
    save_file(
        state,
        destination / "sonicmaster.safetensors",
        metadata={"sonicmaster": "1", "tokenizer": tokenizer.read_text(encoding="utf8")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "vae", "tokenizer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.model, args.vae, args.tokenizer, args.destination)
