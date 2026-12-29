"""Prepare reusable Magenta RealTime 3 style tokens from a local MusicCoCa snapshot."""

import argparse
import sys
import struct
import torch
from torch.nn import functional as F
from pathlib import Path

import numpy as np
from .conversion.convert_stem_fission import verify


def _constants(path):
    """Read only the float constants from the pinned single-subgraph TFLite files."""
    data = np.memmap(path, mode="c", dtype=np.uint8)

    def number(offset):
        return struct.unpack_from("<i", data, offset)[0]

    def field(table, index):
        vtable = table - number(table)
        return table + struct.unpack_from("<H", data, vtable + 4 + 2 * index)[0]

    def follow(offset):
        return offset + number(offset)

    def element(vector, index):
        return follow(vector + 4 * (index + 1))

    model = number(0)
    buffers = follow(field(model, 4))
    graph = element(follow(field(model, 2)), 0)
    tensors = follow(field(graph, 0))

    def read(index):
        tensor = element(tensors, index)
        shape = follow(field(tensor, 0))
        dimensions = struct.unpack_from(f"<{number(shape)}i", data, shape + 4)
        buffer = element(buffers, number(field(tensor, 2)))
        values = follow(field(buffer, 0))
        return torch.frombuffer(data, offset=values + 4, count=number(values) // 4, dtype=torch.float32).reshape(
            dimensions
        )

    return read


def _encode(ids, length, weight):
    def norm(x, index):
        return F.layer_norm(x, (768,), weight(index).flatten(), weight(index - 1).flatten(), eps=1e-6)

    def linear(x, index):
        return F.linear(x, weight(index), weight(index - 1))

    def heads(x, index):
        return linear(x, index).view(1, 128, 12, -1).transpose(1, 2)

    # The checkpoint folds attention scaling into the projections. The first
    # layer has extra shape constants interleaved with its learned tensors.
    x = weight(226)[ids] + weight(225)
    for layer in range(12):
        base = 207 - 16 * layer
        h = norm(x, base + 2 if layer else 219)
        k, v, q = (heads(h, i) for i in ((base, base - 2, base - 4) if layer else (217, 214, 212)))
        logits = 50 * torch.tanh((q @ k.transpose(-2, -1)) / 50)
        attention = logits[..., :length].softmax(-1) @ v[:, :, :length]
        x = x + linear(attention.transpose(1, 2).reshape(128, 768), base - 6 if layer else 202)
        h = norm(x, base - 8 if layer else 200)
        ff = linear(F.gelu(linear(h, base - 10 if layer else 198)), base - 12 if layer else 195)
        x[:, :length] += ff[:, :length]
    h = norm(x, 17)
    k, v = heads(h, 15)[:, :, :length], heads(h, 12)[:, :, :length]
    pooled = (weight(10) @ k.transpose(-2, -1)).softmax(-1) @ v
    return norm(linear(pooled.reshape(1, 3072), 8), 4).flatten()


@torch.inference_mode()
def style_tokens(directory, prompt):
    import sentencepiece as spm

    vocab = directory / "spm.model"
    text = directory / "text_encoder.tflite"
    rvq = directory / "pretrained_vector_quantizer.tflite"
    verify(vocab, "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca")
    verify(text, "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272")
    verify(rvq, "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444")
    tokenizer = spm.SentencePieceProcessor(model_file=str(vocab))
    labels = [1] + tokenizer.encode(prompt.lower())[:127]
    ids = torch.zeros(128, dtype=torch.long)
    ids[: len(labels)] = torch.tensor(labels)
    vector = F.normalize(_encode(ids, len(labels), _constants(text)), dim=0)
    weight = _constants(rvq)
    tokens = []
    for level in range(12):
        index = 24 - 2 * level
        distances = F.linear(vector, weight(index), weight(index - 1)) + vector.square().sum()
        code = int(distances.argmin())
        tokens.append(code)
        if level < 11:
            vector -= weight(36 - level)[code]
    return tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prompt")
    args = parser.parse_args()
    sys.stdout.write(",".join(map(str, style_tokens(args.directory, args.prompt))) + "\n")
