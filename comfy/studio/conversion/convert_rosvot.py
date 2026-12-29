"""Convert locally staged ROSVOT, RWBD and RMVPE checkpoints."""


import numpy as np
import torch
from safetensors.torch import save_file
from .convert_stem_fission import verify
from .convert_rmvpe import mel_filters, triangular_filters


def convert(source, destination):
    # Slaney mel spacing is linear below 1 kHz and logarithmic above.
    step = np.log(6.4) / 27
    mel = np.linspace(30 / (200 / 3), 15 + np.log(12) / step, 82)
    edges = np.where(mel < 15, mel * (200 / 3), 1000 * np.exp((mel - 15) * step))
    data = {"mel_filters": triangular_filters(edges, 512, 24000)}
    for name, digest in {
        "rosvot": "7501fb5f913d971c2f51bcb3063b930027b03206581820a4d2bfdc394c9c3fcb",
        "rwbd": "0bc2d42a6d4b7a05436deb937e2deda1c12de49e5687cfda0bdf6a430120dcd2",
        "rmvpe": "19dc1809cf4cdb0a18db93441816bc327e14e5644b72eeaae5220560c6736fe2",
    }.items():
        path = source / name / "model.pt"
        verify(path, digest)
        file = torch.load(path, map_location="cpu", weights_only=True)
        for k, v in file.get("state_dict", file)["model"].items():
            if k.startswith(("pitch_decoder.note_bd_out.", "unet.tf.")):
                continue
            data[name + "." + k.replace("net.net.", "net.")] = v
    data["rmvpe.filters"] = mel_filters()
    destination.mkdir(exist_ok=True, parents=True)
    save_file(data, destination / "rosvot.safetensors", metadata={"rosvot": "m4singer"})


if __name__ == "__main__":
    from . import run_conversion

    run_conversion(convert, __doc__)
