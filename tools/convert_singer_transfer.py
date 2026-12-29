"""Package Seed-VC 44k v2 or YingMusic-SVC with shared offline voice components."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from tools.convert_stem_fission import verify

MODELS = {
    "seed_vc": "42aef93ffe65857c840d270252fa040f7ba04514945ec460f3ac1ac2a96de684",
    "yingmusic": "8e4b83e18669b046be79e7c6a979ad33f162d2a75c40213d998ad5687d7c6054",
}


def read(path, digest):
    verify(path, digest)
    return torch.load(path, weights_only=True, map_location="cpu")


def convert(variant, checkpoint, whisper, camp, vocoder, destination):
    model = read(checkpoint, MODELS[variant])["net"]
    verify(whisper, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b")
    state = {"whisper." + k[14:]: v for k, v in load_file(whisper).items() if k.startswith("model.encoder.")}
    for key, value in read(camp, "3388cf5fd3493c9ac9c69851d8e7a8badcfb4f3dc631020c4961371646d5ada8").items():
        state["speaker." + key.replace("xvector.dense.", "dense.")] = value
    voc = read(vocoder, "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357")["generator"]
    for key, value in voc.items():
        if key.endswith("weight_g"):
            continue
        if key.endswith("weight_v"):
            value = torch._weight_norm(value, voc[key[:-1] + "g"], 0)
            key = key[:-2]
        state["vocoder." + key] = value
    for key, value in model["length_regulator"].items():
        key = key.removeprefix("module.")
        if key not in ("f0_mask", "mask_token", "embedding.weight"):
            state["regulator." + key] = value
    for key, value in model["cfm"].items():
        key = key.removeprefix("module.").removeprefix("estimator.")
        if not key.startswith(
            ("transformer.", "cond_projection.", "cond_x_merge_linear.", "final_mlp.", "t_embedder.mlp.")
        ):
            continue
        if "skip_in_linear" in key and int(key.split(".")[2]) <= 8:
            continue
        state["flow." + key] = value
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / (variant + ".safetensors"), metadata={"singer_transfer": variant})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=MODELS)
    for arg in ("checkpoint", "whisper", "camp", "vocoder"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(**vars(args))
