"""Prepare reusable Magenta RealTime 3 style tokens from a local MusicCoCa snapshot."""

import argparse
import sys
from pathlib import Path

import numpy as np
from tools.convert_stem_fission import verify


def style_tokens(directory, prompt):
    from ai_edge_litert.interpreter import Interpreter
    import sentencepiece as spm

    vocab = directory / "spm.model"
    text = directory / "text_encoder.tflite"
    rvq = directory / "pretrained_vector_quantizer.tflite"
    verify(vocab, "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca")
    verify(text, "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272")
    verify(rvq, "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444")
    tokenizer = spm.SentencePieceProcessor(model_file=str(vocab))
    labels = [1] + tokenizer.encode(prompt.lower())[:127]
    ids = np.zeros(128, dtype=np.int32)
    ids[: len(labels)] = labels
    encoder = Interpreter(model_path=str(text))
    encoder.allocate_tensors()
    for info in encoder.get_input_details():
        data = ids if info["dtype"] == np.int32 else (np.arange(128) >= len(labels)).astype(np.float32)
        encoder.set_tensor(info["index"], data.reshape(info["shape"]))
    encoder.invoke()
    vector = encoder.get_tensor(encoder.get_output_details()[0]["index"]).astype(np.float32)
    vector /= max(np.linalg.norm(vector), 1e-12)
    quantizer = Interpreter(model_path=str(rvq))
    quantizer.allocate_tensors()
    info = quantizer.get_input_details()[0]
    quantizer.set_tensor(info["index"], vector.reshape(info["shape"]))
    quantizer.invoke()
    return quantizer.get_tensor(quantizer.get_output_details()[0]["index"]).flatten()[:12].tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("prompt")
    args = parser.parse_args()
    sys.stdout.write(",".join(map(str, style_tokens(args.directory, args.prompt))) + "\n")
