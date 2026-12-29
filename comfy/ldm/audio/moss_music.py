"""Native MOSS Music instruction following with three audio feature injections."""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ... import audio as audio_ops, model_management as mm, utils
from ...audio_encoders.whisper import EncoderLayer, WhisperFeatureExtractor
from ...ops import manual_cast as ops
from ...text_encoders import llama
from ...text_encoders.tokenizer import Qwen2Tokenizer
from .managed import managed


class Encoder(nn.Module):
    def __init__(self, width=1280, stem=480, heads=20, layers=32, taps=(8, 16, 24)):
        super().__init__()
        self.taps = taps
        self.conv1 = ops.Conv2d(1, stem, 3, 2, 1)
        self.conv2 = ops.Conv2d(stem, stem, 3, 2, 1)
        self.conv3 = ops.Conv2d(stem, stem, 3, 2, 1)
        self.stem_proj = ops.Linear(stem * 16, width)
        self.layers = nn.ModuleList(EncoderLayer(width, heads, 4 * width, operations=ops) for _ in range(layers))
        self.layer_norm = ops.LayerNorm(width)

    def forward(self, x):
        x = x.unsqueeze(1)
        for conv in (self.conv1, self.conv2, self.conv3):
            x = F.gelu(conv(x))
        x = self.stem_proj(x.permute(0, 3, 1, 2).flatten(2))
        half = x.shape[-1] // 2
        freq = torch.exp((-math.log(10000) / (half - 1)) * torch.arange(half, device=x.device, dtype=torch.float32))
        phase = torch.arange(x.shape[1], device=x.device)[:, None] * freq
        x = x + torch.cat((phase.sin(), phase.cos()), dim=-1).to(x)
        states = []
        for index, layer in enumerate(self.layers):
            mm.throw_exception_if_processing_interrupted()
            x = layer(x)
            if index in self.taps:
                states.append(x)
        return self.layer_norm(x), states


class Adapter(nn.Module):
    def __init__(self, width=1280, hidden=8192, output=4096):
        super().__init__()
        self.gate_proj = ops.Linear(width, hidden, bias=False)
        self.up_proj = ops.Linear(width, hidden, bias=False)
        self.down_proj = ops.Linear(hidden, output, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class AudioTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.audio_encoder = Encoder()
        self.audio_adapter = Adapter()
        self.deepstack_audio_merger_list = nn.ModuleList(Adapter() for _ in range(3))

    def forward(self, x):
        output, states = self.audio_encoder(x)
        return self.audio_adapter(output)[0], [
            layer(state)[0] for layer, state in zip(self.deepstack_audio_merger_list, states)
        ]


def features(audio):
    wave = audio["waveform"]
    if wave.shape[0] != 1 or not 0.1 <= wave.shape[-1] / audio["sample_rate"] <= 600:
        raise ValueError("Provide one recording between 0.1 and 600 seconds")
    mono = audio_ops.resample(wave.cpu().float().mean(1, keepdim=True), audio["sample_rate"], 16000)
    extractor = WhisperFeatureExtractor()
    extractor.n_samples = mono.shape[-1]
    return extractor(mono)


def prompt_ids(tokenizer, question, count):
    prefix = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    ids = tokenizer.encode(prefix)
    if count:
        ids.extend([151669] + [151654] * count + [151670])
        question = "\n" + question
    ids.extend(tokenizer.encode(question, split_special_tokens=True))
    ids.extend(tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n"))
    return ids


class MusicAssistant:
    def __init__(self, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("moss_music") != "8b-instruct":
            raise ValueError("Expected converted MOSS Music 8B Instruct")
        self.tokenizer = Qwen2Tokenizer.from_pretrained(Path(llama.__file__).parent / "qwen25_tokenizer")
        weights.pop("audio_encoder.embed_positions.inv_timescales", None)
        language = {
            "model." + k.removeprefix("language_model."): weights.pop(k)
            for k in list(weights)
            if k.startswith(("language_model.", "lm_head."))
        }
        with torch.device("meta"):
            tower = AudioTower()
            model = llama.Qwen3_8B({}, torch.bfloat16, "meta", ops)
        self.tower = managed(tower, weights)
        self.language = managed(model, language)

    @torch.inference_mode()
    def answer(self, question, max_tokens, temperature, seed, audio=None):
        device = self.language.load_device
        dtype = torch.bfloat16 if mm.should_use_bf16(device=device) else torch.float32
        count = 0
        stack = None
        if audio is not None:
            mel = features(audio)
            mm.load_models_gpu([self.tower], memory_required=mel.shape[-1] * 51200)
            encoded, stack = self.tower.model(mel.to(self.tower.load_device, dtype))
            count = encoded.shape[0]
        ids = prompt_ids(self.tokenizer, question, count)
        if len(ids) + max_tokens > 40960:
            raise ValueError("Prompt and answer exceed the 40960 token context")
        mm.load_models_gpu(
            [self.language],
            memory_required=(len(ids) + max_tokens) * 36 * 2 * 1024 * torch.empty((), dtype=dtype).element_size(),
        )
        model = self.language.model
        tokens = torch.tensor([ids], device=device)
        embeddings = model.get_input_embeddings()(tokens, out_dtype=dtype)
        mask = tokens == 151654
        if count:
            embeddings[mask] = encoded.to(embeddings)
        result = model.generate(
            embeds=embeddings,
            deepstack_embeds=stack,
            visual_pos_masks=mask,
            max_length=max_tokens,
            do_sample=temperature > 0,
            temperature=temperature or 1.0,
            seed=seed,
            execution_dtype=dtype,
        )
        return self.tokenizer.decode(result, skip_special_tokens=True).strip()
