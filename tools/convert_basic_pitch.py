"""Convert Spotify Basic Pitch's published ICASSP 2022 ONNX checkpoint to native weights."""

import argparse
from pathlib import Path

import onnx
import torch
from onnx.numpy_helper import to_array
from safetensors.torch import save_file

from tools.convert_stem_fission import verify

DIGEST = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


def convert(source, destination):
    verify(source, DIGEST)
    graph = onnx.load(source, load_external_data=False).graph
    tensors = {t.name: torch.from_numpy(to_array(t).copy()) for t in graph.initializer}

    def read(index, position=1):
        return tensors[graph.node[index].input[position]]

    state = {
        "kernel": torch.cat([read(6), read(10)]).squeeze(2),
        "lowpass": read(17).squeeze(2),
        "scale": read(185).reshape(1, 309, 1),
        "gain": read(211),
        "offset": read(212),
    }
    for name, index in [
        ("onset", 230),
        ("harmonic", 231),
        ("contour", 233),
        ("semitone", 238),
        ("note", 240),
        ("attack", 245),
    ]:
        state[name + ".weight"] = read(index)
        state[name + ".bias"] = read(index, 2)
    destination.mkdir(exist_ok=True, parents=True)
    save_file(state, destination / "basic_pitch.safetensors", metadata={"basic_pitch": "icassp_2022"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)
