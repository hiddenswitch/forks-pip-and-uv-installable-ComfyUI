"""Pack verified SoulX-Singer SVC and Whisper Base for offline inference."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from tools.convert_stem_fission import verify


def convert(source, whisper, destination):
    checkpoint = source / "model-svc.pt"
    verify(checkpoint, "38e72d9e15be6eef3cc937daaf81421a7b5b546816786530bb9aa346cee5d43c")
    verify(whisper, "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b")
    data = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    state = {"whisper." + k[14:]: v for k, v in load_file(whisper).items() if k.startswith("model.encoder.")}
    for key, value in data.items():
        if key.startswith("vocoder.model."):
            key = key.replace("vocoder.model.", "vocoder.")
        elif key.startswith("mel.model."):
            key = key.replace("mel.model.", "mel.")
        else:
            key = "singer." + key.removeprefix("cfm_decoder.model.").removeprefix("diff_estimator.")
        state[key] = value
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / "soulx_svc.safetensors", metadata={"soulx": "svc"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("whisper", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    convert(args.source, args.whisper, args.destination)
