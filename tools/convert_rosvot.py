"""Convert locally staged ROSVOT, RWBD and RMVPE checkpoints."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from tools.convert_stem_fission import verify
from tools.convert_rmvpe import mel_filters


def convert(source, destination):
    from librosa.filters import mel

    data = {"mel_filters": torch.from_numpy(mel(sr=24000, n_fft=512, n_mels=80, fmin=30, fmax=12000))}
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.destination)
