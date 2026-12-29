"""Pack verified SoulX-Singer SVC and Whisper Base for offline inference."""

import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from tools.convert_stem_fission import verify


def convert(source, whisper, destination, phones=None):
    if phones is not None:
        verify(phones, "1f28c4fdf8e9b68af42ef706b92b7fa86eb857555610ba271d84148776d5c3b8")
        checkpoint = source / "model.pt"
        verify(checkpoint, "447eaf41f91a6b6659d55e9ec3c9b809221724fb8592aebaec35a23751a5b500")
        return pack(checkpoint, {}, destination, {"soulx": "svs", "phones": phones.read_text(encoding="utf8")})
    checkpoint = source / "model-svc.pt"
    verify(checkpoint, "38e72d9e15be6eef3cc937daaf81421a7b5b546816786530bb9aa346cee5d43c")
    verify(whisper, "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b")
    state = {"whisper." + k[14:]: v for k, v in load_file(whisper).items() if k.startswith("model.encoder.")}
    pack(checkpoint, state, destination, {"soulx": "svc"})


def pack(checkpoint, state, destination, metadata):
    data = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    for key, value in data.items():
        if key.startswith("vocoder.model."):
            key = key.replace("vocoder.model.", "vocoder.")
        elif key.startswith("mel.model."):
            key = key.replace("mel.model.", "mel.")
        else:
            key = "singer." + key.removeprefix("cfm_decoder.model.").removeprefix("diff_estimator.")
        state[key] = value
    destination.mkdir(parents=True, exist_ok=True)
    save_file(state, destination / ("soulx_" + metadata["soulx"] + ".safetensors"), metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("whisper", type=Path, nargs="?")
    parser.add_argument("--phones", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    args = parser.parse_args()
    if bool(args.whisper) == bool(args.phones):
        parser.error("supply Whisper for conversion or --phones for synthesis")
    convert(args.source, args.whisper, args.destination, args.phones)
