"""Pack verified MOSS Music 8B Instruct shards into one offline checkpoint."""

import argparse
from pathlib import Path

from safetensors.torch import load_file, save_file

from tools.convert_stem_fission import verify

HASHES = (
    "63edf20789c6fa3bac2fb635a097a927a64237d488ffa29c2e1a946c84490f3f",
    "b2473dec1d6a648372beaf906d26477f73e271de8f0c8eaa8d5b7147518c666c",
    "5b00d237df0fc68b5d17504ce02dcdae1a724424042d47d6156c5cf60706f4e6",
    "e598e7a6d470f4766639abafef01670dff46cda3c636aea64d0801cc26309584",
)


def convert(source, destination):
    weights = {}
    for i, digest in enumerate(HASHES, 1):
        path = source / f"model-{i:05d}-of-00004.safetensors"
        verify(path, digest)
        weights.update(load_file(path))
    destination.mkdir(parents=True, exist_ok=True)
    save_file(weights, destination / "moss_music_8b.safetensors", metadata={"moss_music": "8b-instruct"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)
