"""Build native HeartCodec and HeartMuLa checkpoints from verified local shards."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from tools.convert_stem_fission import verify

SHARDS = {
    "model-00001-of-00002.safetensors": "50d2c022468a0e127992d99e02117d2efbad2b10fddc8ceaf09550f154e185d4",
    "model-00002-of-00002.safetensors": "6f319d0f5b31858dfe98bd8fc89d3083cbfff74ac75a0531f1a7b86949197917",
}


MULA_SHARDS = {
    "model-00001-of-00004.safetensors": "4815367cdbddc0192abe3dbe81e2ae6a6e8978a39ad4dd1d26a20e445b3aeea6",
    "model-00002-of-00004.safetensors": "f079416ba4c0570231f7a2830a2e95033336a8b3528d1c033a07923a25f4b5d7",
    "model-00003-of-00004.safetensors": "b43cd60ff50033fa9a5e08c4eb26edff55d5e95e0a313592804ab026ed3b895d",
    "model-00004-of-00004.safetensors": "07c5f5820c0c00f0b8ad4544ed8a24ae1888f7d8c8a5d8bb3cdaba418a39cf2f",
}


COVER_SHARDS = {
    "model-00001-of-00005.safetensors": "49e1aeef5e59b3d041a199d7b794ce109d7a4c19ddf1de007d76b6ca45db6ab1",
    "model-00002-of-00005.safetensors": "b3a7098ac8d2bc1a36bc86b06810b7f6abe9bf6e87060acf645bfce6c2fb5cad",
    "model-00003-of-00005.safetensors": "e41847e7693378c1cec04dcac791156e9f33ef8bba6ad42c0662e207ba97a95b",
    "model-00004-of-00005.safetensors": "77502e78a03432a607c4833c309b06659a1cd60b62236335735b72c148ecab52",
    "model-00005-of-00005.safetensors": "7035def91cdbf20ecc44219414b8d1fedac391bb88b732424a76fe65c8612c63",
}


def convert(source, destination, tokenizer=None, style=None):
    shards = SHARDS if tokenizer is None else MULA_SHARDS
    if style is not None:
        if tokenizer is not None:
            raise ValueError("Pass only one of --style or --tokenizer")
        shards = COVER_SHARDS
        tokenizer = source / "tokenizer.json"
    data = {}
    for filename, digest in shards.items():
        verify(source / filename, digest)
        data.update(load_file(source / filename))
    destination.mkdir(exist_ok=True, parents=True)
    if tokenizer is not None:
        verify(tokenizer, "79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4")
        if style is not None:
            verify(style / "model.safetensors", "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd")
            verify(style / "tokenizer.json", "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a")
            data.update({"style." + k: v for k, v in load_file(style / "model.safetensors").items()})
            # Keep expanded FP32 weights evictable while safetensors serializes the model.
            with TemporaryDirectory(dir=destination) as scratch:
                for index, (key, tensor) in enumerate(data.items()):
                    if tensor.dtype != torch.float32:
                        mapped = torch.from_file(
                            str(Path(scratch) / str(index)), shared=True, size=tensor.numel(), dtype=torch.float32
                        )
                        data[key] = mapped.view(tensor.shape).copy_(tensor)
                save_file(
                    data,
                    destination / "mulacover.safetensors",
                    metadata={
                        "mulacover": "v1",
                        "tokenizer": tokenizer.read_text(encoding="utf8"),
                        "style_tokenizer": (style / "tokenizer.json").read_text(encoding="utf8"),
                    },
                )
                data.clear()
                del mapped
            return
        save_file(
            data,
            destination / "heartmula_3b_hny.safetensors",
            metadata={"heartmula": "3b-hny", "tokenizer": tokenizer.read_text(encoding="utf8")},
        )
        return
    state = {}
    for key, tensor in data.items():
        if key.startswith("scalar_model.decoder."):
            name = key.removeprefix("scalar_model.")
            if name.endswith(".parametrizations.weight.original0"):
                continue
            if name.endswith(".parametrizations.weight.original1"):
                tensor = torch._weight_norm(tensor, data[key[:-1] + "0"], 0)
                name = name.removesuffix(".parametrizations.weight.original1") + ".weight"
        elif key.startswith(
            ("flow_matching.estimator.", "flow_matching.cond_feature_emb.", "flow_matching.vq_embed.project_out.")
        ):
            name = "flow." + key.removeprefix("flow_matching.").removeprefix("vq_embed.")
        else:
            continue
        state[name] = tensor.contiguous()
    state["flow.codebooks"] = torch.cat([data[f"flow_matching.vq_embed.layers.{i}._codebook.embed"] for i in range(8)])
    save_file(state, destination / "heartcodec_20260123.safetensors", metadata={"heartcodec": "20260123"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("models/audio_encoders"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Convert the HeartMuLa generator instead, embedding this HeartMuLaGen tokenizer.json",
    )
    parser.add_argument("--style", type=Path, help="Convert MuLaCover with the local Qwen3-Embedding-0.6B folder")
    args = parser.parse_args()
    convert(args.source, args.destination, args.tokenizer, args.style)
