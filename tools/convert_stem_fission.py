"""Convert the original Meta Stem Fission and DeFormer files to one safetensors per variant."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

from comfy.ldm.deformer.model import VARIANTS
from comfy.ldm.stem_fission.models import MODELS

# facebook/stem-fission at ae009a93ae9a4eeecc05568b55ce9f13056ca335
SHA256 = {
    "stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt": "1b0c2502a00881cf2d9448030fd36070159c257a52eabc74890b93ddbfa0e8eb",
    "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt": "c089cc9b9369fda43719edb570abfd07ae90e8e97d4683e08dae66e0d6cf6528",
    "stem-fission-v1-Large-bass-ebeedc44.pt": "ebeedc44bbda1b64a4640c20b218326ae4bb34ce2ac99e070b604f1d72b54f5d",
    "stem-fission-v1-Large-drums-d6cba0a7.pt": "d6cba0a7d0a549e09a0ade99a0e9678b76b4d3e05b6840b868324fe23a35fac2",
    "stem-fission-v1-Large-encoder-8045edcd.pt": "8045edcdb23bb2c459b9a8ffc6d4654a3938d0bc255d7e64f1b551ba56318269",
    "stem-fission-v1-Large-vocals-9b7b98a7.pt": "9b7b98a72ad7f755ece33f4487fbeaedb1675a5706ea5548097a0d4332ce6331",
    "stem-fission-v1-Small-encoder-da2aaa09.pt": "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
    "stem-fission-v1-Small-separator-967e9642.pt": "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3",
}


# facebook/DeFormer at 5e8783ca563f997dc697bc10c0241a1e42d63ee7
SHA256.update(
    {
        "deformer_m.pt": "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
        "deformer_paper.pt": "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81",
        "deformer_paper_adv.pt": "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98",
        "deformer_s.pt": "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
    }
)


def verified_weights(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != SHA256[path.name]:
        raise ValueError(f"Invalid checkpoint checksum: {path.name}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def convert(source, variant, destination):
    destination.mkdir(parents=True, exist_ok=True)
    if variant in VARIANTS:
        data = verified_weights(source / f"{variant}.pt")
        readout = len(VARIANTS[variant][0]) - 2
        state = {}
        for key, value in data["model"].items():
            key = key.replace(".layers.", ".").replace(".q_norm.scale", ".q_scale").replace(".k_norm.scale", ".k_scale")
            key = key.replace(f"upsamplers.{readout}.slots.", "readouts.")
            state[key] = value.float().contiguous()
        save_file(state, destination / f"{variant}.safetensors", metadata={"deformer": variant})
        return
    spec = MODELS[variant]
    components = {"encoder": spec.encoder_weights}
    components.update({f"separator.{names[0]}": name for names, name in spec.separator_weights.items()})
    state = {}
    for prefix, filename in components.items():
        for key, weight in verified_weights(source / filename).items():
            state[f"{prefix}.{key}"] = weight.contiguous()
    save_file(state, destination / f"stem-fission-{variant}.safetensors", metadata={"stem_fission": variant})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("variant", choices=[*MODELS, *VARIANTS])
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.variant, args.destination)
