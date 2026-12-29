"""Convert local separation and restoration checkpoints to one safetensors per variant."""

import argparse
import hashlib
from fractions import Fraction
from pathlib import Path

import numpy as np

import torch
from safetensors.torch import load_file, save_file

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


ROFORMER_FILES = {
    "roformer_bs_317": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
    "roformer_karaoke": "mel_band_roformer_karaoke_becruily.ckpt",
    "roformer_instrumental": "mel_band_roformer_instrumental_becruily.ckpt",
    "roformer_dereverb": "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt",
    "roformer_duality_v2": "melband_roformer_instvox_duality_v2.ckpt",
}
SHA256.update(
    {
        "model_bs_roformer_ep_317_sdr_12.9755.ckpt": "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa",
        "mel_band_roformer_karaoke_becruily.ckpt": "d3aa262ac01df870b9fc033e9c7b6cad33fe04fc9c148b6c40841326a515a0e0",
        "mel_band_roformer_instrumental_becruily.ckpt": "a8da6632a1c25efb1c9be783ce9ea367d226d4b918cd6c3717c8b1d7a396041d",
        "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt": "9262877b87e9ebb0fb808a456b0a411fa677f5df31c8383c1254af531c078970",
        "melband_roformer_instvox_duality_v2.ckpt": "b4a69558708f2857e36ac86a0e03ed95c4e3d8b9c5b8113963987d0d7df7e20f",
    }
)


DEMUCS_FILES = {
    "htdemucs": ["955717e8-8726e21a.th"],
    "htdemucs_ft": ["f7e0c4bc-ba3fe64a.th", "d12395a8-e57c48e6.th", "92cfc3b6-ef3bcb9c.th", "04573f0d-f3cf25b2.th"],
    "htdemucs_6s": ["5c90dfd2-34c22ccb.th"],
}
SHA256.update(
    {
        "955717e8-8726e21a.th": "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4",
        "f7e0c4bc-ba3fe64a.th": "ba3fe64ae8ef66ac9a4857222ce48efbdc5eb3ad375cb79dd13debee5aaa4066",
        "d12395a8-e57c48e6.th": "e57c48e6b0e38af4f7118d7bd08c49f0a0c0edf7d09143bdd902ea0d237303e6",
        "92cfc3b6-ef3bcb9c.th": "ef3bcb9c8b40d14ae5d51b6db2587339cc12c6b77c0be151ce6d69002e087bf2",
        "04573f0d-f3cf25b2.th": "f3cf25b222c4eed7cd49dd8b2c9597d50c18bd154090f7b919cfa5f93cf22c49",
        "5c90dfd2-34c22ccb.th": "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd",
    }
)


BEAT_FILES = {
    "final0.ckpt": "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331",
    "final1.ckpt": "365b553f43750717c907f32fbc42910f3b264d616654583df6e44472c93ead80",
    "final2.ckpt": "8f810c0a44d3a979b0372b00fa61b4e3f83a8f2a6d963c7791b9d4852cdd1abc",
}
SHA256.update(BEAT_FILES)
BEAT_VARIANTS = {"beat_this_" + k[:-5]: k for k in BEAT_FILES}
SHA256["pytorch_model.bin"] = "99d9af7f1ff20e63c393035513a655392818d66b4d7fc23d658175c1f15e8d76"


class TrainingMetadata:
    """Discard non-tensor configuration fields from the pinned Apollo checkpoint."""

    def __init__(self, *args, **kwargs):
        pass


SAM_AUDIO = {
    "sam-audio-small": "8c44fda9821fd9f2ec8977304e3c0f55290d9eacb6bbf25b4b8fb1f69c2a8c06",
    "sam-audio-base": "b5f3e29ea7a9e80e90a00da495a8aafe890571f371c4bfb88c052c65a5636839",
    "sam-audio-large": "ca55418b1d23e8c8a4dcc55f259d9801c8f79da0131a66e525d862c1289e3c4f",
}


def verify(path, checksum):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"Invalid checkpoint checksum: {path.name}")


def verified_weights(path):
    verify(path, SHA256[path.name])
    if path.name == "pytorch_model.bin":
        names = torch.serialization.get_unsafe_globals_in_checkpoint(path)
        with torch.serialization.safe_globals([(TrainingMetadata, name) for name in names]):
            return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class DemucsTrainingClass:
    """Inert placeholder for the class reference in the original package."""


def demucs_state(path):
    # Older packages store a class object and numpy scalar metrics next to the state dict.
    allowed = [
        (DemucsTrainingClass, "demucs.htdemucs.HTDemucs"),
        Fraction,
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
    ]
    with torch.serialization.safe_globals(allowed):
        weights = verified_weights(path)["state"]
    for name, tensor in weights.items():
        tensor = tensor.float().contiguous()
        if ".cross_attn.in_proj_" in name:
            q, k, v = tensor.chunk(3)
            yield name.replace("in_proj_", "query."), q.clone()
            yield name.replace("in_proj_", "kv."), torch.cat((k, v))
        else:
            yield name.replace("in_proj_", "in_proj."), tensor


def convert_sam_audio(source, variant, destination, t5):
    if t5 is None:
        raise ValueError("SAM Audio requires --t5 pointing to the local t5-base folder")
    checkpoint = source / "checkpoint.pt"
    verify(checkpoint, SAM_AUDIO[variant])
    verify(t5 / "model.safetensors", "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4")
    verify(t5 / "tokenizer.json", "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066")
    data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = {}
    for name, value in data.items():
        if name.startswith("vision_encoder.") or name.endswith(".weight_g"):
            continue
        if name.endswith(".weight_v"):
            # Fold DACVAE weight normalization once on CPU.
            value = torch._weight_norm(value, data[name[:-1] + "g"], 0)
            name = name[:-2]
        state[name] = value.contiguous()
    text = load_file(t5 / "model.safetensors")
    state.update({"text." + k: v for k, v in text.items() if k.startswith(("shared.", "encoder."))})
    metadata = {"sam_audio": variant, "tokenizer": (t5 / "tokenizer.json").read_text(encoding="utf8")}
    save_file(state, destination / f"{variant}.safetensors", metadata=metadata)


def convert(source, variant, destination, t5=None):
    destination.mkdir(parents=True, exist_ok=True)
    if variant in SAM_AUDIO:
        return convert_sam_audio(source, variant, destination, t5)
    if variant == "apollo":
        data = verified_weights(source / "pytorch_model.bin")
        save_file(data, destination / "apollo.safetensors", metadata={"apollo": "v1"})
        return
    if variant in DEMUCS_FILES:
        state = {}
        for i, filename in enumerate(DEMUCS_FILES[variant]):
            state.update({f"{i}.{k}": tensor for k, tensor in demucs_state(source / filename)})
        save_file(state, destination / f"{variant}.safetensors", metadata={"htdemucs": variant})
        return
    if variant in ROFORMER_FILES or variant in BEAT_VARIANTS:
        if variant in BEAT_VARIANTS:
            raw = verified_weights(source / BEAT_VARIANTS[variant])["state_dict"]
            data = {key.removeprefix("model."): tensor for key, tensor in raw.items()}
            metadata = {"beat_this": variant.removeprefix("beat_this_")}
        else:
            data = verified_weights(source / ROFORMER_FILES[variant])
            metadata = {"roformer": variant}
        # Training aliases rotary frequencies across blocks. Safetensors requires independent storage.
        state = {k: v.clone() if k.endswith(".freqs") else v.contiguous() for k, v in data.items()}
        save_file(
            state,
            destination / f"{variant}.safetensors",
            metadata=metadata,
        )
        return
    if variant in VARIANTS:
        data = verified_weights(source / f"{variant}.pt")
        readout = len(VARIANTS[variant][0]) - 2
        state = {}
        for key, value in data["model"].items():
            key = key.replace(".layers.", ".").replace(".q_norm.scale", ".q_scale").replace(".k_norm.scale", ".k_scale")
            key = key.replace(f"upsamplers.{readout}.slots.", "readouts.")
            state[key] = value.float().contiguous()
        save_file(
            state,
            destination / f"{variant}.safetensors",
            metadata={"deformer": variant},
        )
        return
    spec = MODELS[variant]
    components = {"encoder": spec.encoder_weights}
    components.update({f"separator.{names[0]}": name for names, name in spec.separator_weights.items()})
    state = {}
    for prefix, filename in components.items():
        for key, weight in verified_weights(source / filename).items():
            state[f"{prefix}.{key}"] = weight.contiguous()
    save_file(
        state,
        destination / f"stem-fission-{variant}.safetensors",
        metadata={"stem_fission": variant},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "variant", choices=[*MODELS, *VARIANTS, *ROFORMER_FILES, *DEMUCS_FILES, "apollo", *SAM_AUDIO, *BEAT_VARIANTS]
    )
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    parser.add_argument("--t5", type=Path)
    args = parser.parse_args()
    convert(args.source, args.variant, args.destination, args.t5)
