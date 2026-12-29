"""Convert the original Meta Stem Fission files to one safetensors per variant."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import save_file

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
    "stem-fission-v1-Small-separator-967e9642.pt": "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3"
}


def convert(source, variant, destination):
    spec = MODELS[variant]
    components = {"encoder": spec.encoder_weights}
    components.update({f"separator.{names[0]}": name for names, name in spec.separator_weights.items()})
    state = {}
    for prefix, filename in components.items():
        path = source / filename
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != SHA256[filename]:
            raise ValueError(f"Invalid checkpoint checksum: {filename}")
        for key, weight in torch.load(path, map_location="cpu", weights_only=True, mmap=True).items():
            state[f"{prefix}.{key}"] = weight.contiguous()
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / f"stem-fission-{variant}.safetensors", metadata={"stem_fission": variant})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("variant", choices=MODELS)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.variant, args.destination)
