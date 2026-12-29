"""Package the verified RMVPE vocal pitch checkpoint with its HTK filter bank."""


import numpy as np
import torch
from safetensors.torch import save_file
from .convert_stem_fission import verify


def mel_filters():
    bounds = 2595 * np.log10(1 + np.array([30, 8000]) / 700)
    edges = 700 * (10 ** (np.linspace(*bounds, 130) / 2595) - 1)
    return triangular_filters(edges, 1024, 16000)


def triangular_filters(edges, fft, rate):
    bins = np.fft.rfftfreq(fft, 1 / rate)
    ramps = edges[:, None] - bins
    widths = np.diff(edges)[:, None]
    filters = np.maximum(0, np.minimum(-ramps[:-2] / widths[:-1], ramps[2:] / widths[1:])).astype(np.float32)
    filters *= 2 / (edges[2:] - edges[:-2])[:, None]
    return torch.from_numpy(filters)


def convert(source, destination):
    verify(source, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193")
    state = torch.load(source, map_location="cpu", weights_only=True)
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    state["filters"] = mel_filters()
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / "rmvpe.safetensors", metadata={"rmvpe": "16k"})


if __name__ == "__main__":
    from . import run_conversion

    run_conversion(convert, __doc__)
