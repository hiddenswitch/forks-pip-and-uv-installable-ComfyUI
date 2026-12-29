"""Convert Spotify Basic Pitch's published ICASSP 2022 ONNX checkpoint to native weights."""

import math

import torch
from safetensors.torch import save_file

from .convert_stem_fission import verify

DIGEST = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"


def convert(source, destination):
    verify(source, DIGEST)
    # These are raw little-endian float initializers in the exact SHA-256 pinned
    # ICASSP graph above. A different export must never use these offsets.
    data = bytearray(source.read_bytes())

    def read(offset, *shape):
        return torch.frombuffer(data, dtype=torch.float32, count=math.prod(shape), offset=offset).reshape(shape)

    state = {
        "kernel": torch.cat([read(155636, 36, 1, 256), read(192573, 36, 1, 256)]),
        "lowpass": read(94028, 1, 1, 256),
        "scale": read(85141, 1, 309, 1),
        "gain": read(87155, 1),
        "offset": read(87052, 1),
    }
    for name, weights, bias, shape in [
        ("onset", 125993, 84002, (32, 8, 5, 5)),
        ("harmonic", 95091, 84455, (8, 8, 3, 39)),
        ("contour", 125117, 86948, (1, 8, 5, 5)),
        ("semitone", 87718, 86715, (32, 1, 7, 7)),
        ("note", 151630, 86620, (1, 32, 7, 3)),
        ("attack", 154408, 86527, (1, 33, 3, 3)),
    ]:
        state[name + ".weight"] = read(weights, *shape)
        state[name + ".bias"] = read(bias, shape[0])
    destination.mkdir(exist_ok=True, parents=True)
    save_file(state, destination / "basic_pitch.safetensors", metadata={"basic_pitch": "icassp_2022"})


if __name__ == "__main__":
    from . import run_conversion

    run_conversion(convert, __doc__)
