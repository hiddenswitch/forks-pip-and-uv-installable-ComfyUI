"""MuLaCover lead sheet conditioning and Qwen3 style embedding."""

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from ... import model_management as mm, utils
from ...ops import manual_cast as ops
from ...text_encoders.llama import Llama2_, Qwen3_06BConfig
from ..audio.managed import managed
from .generator import Generator, Norm, Prompt, Transformer, rotary_table, rotate


def lead_sheet(score, melody, drums, chords):
    def tick(sample):
        return int(sample * score["bpm"] / (15 * score["sample_rate"]) + 0.5)

    events = []
    for note in score["notes"]:
        program = note.get("program", score["program"])
        role = 1 if program == drums else 0 if program == melody else 2 if program == chords else None
        if role is not None:
            start = tick(note["start"])
            events.append((role, start, max(start + 1, tick(note["end"])), note["pitch"]))
    if not events:
        raise ValueError("No notes matched the selected MIDI programs")
    length = max(e[2] for e in events)
    if length > 5000:
        raise ValueError("MuLaCover accepts at most 5000 sixteenth notes")
    notes = torch.zeros(length, 128, 2)
    percussion = torch.zeros(length, 128)
    harmony = torch.zeros(length, 12)
    for role, start, end, pitch in events:
        if role == 0:
            notes[start, pitch, 0] = 1
            notes[start + 1 : end, pitch, 1] = 1
        elif role == 1:
            percussion[start:end, pitch] = 1
        else:
            harmony[start:end, pitch % 12] = 1
    return notes.flatten(1), percussion, harmony


class Adaptor(nn.Module):
    def __init__(self):
        super().__init__()
        self.pianoroll_proj = ops.Linear(256, 24)
        self.drum_pianoroll_proj = ops.Linear(128, 24)
        self.chord_proj = ops.Linear(12, 24)
        self.fusion_proj = ops.Linear(72, 512)
        self.decoder = Transformer(2, 8, 8, 512, 2048)
        self.out_proj = ops.Linear(512, 3072)

    def forward(self, notes, drums, chords):
        x = self.fusion_proj(
            torch.cat((self.pianoroll_proj(notes), self.drum_pianoroll_proj(drums), self.chord_proj(chords)), -1)
        )
        return self.out_proj(self.decoder(x, 0, self.decoder.buffers_for(x, x.size(1)), causal=False))


class Cross(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.head = width // heads
        for key in ("q_proj", "k_proj", "v_proj", "output_proj"):
            setattr(self, key, ops.Linear(width, width, bias=False))

    def split(self, x):
        return x.unflatten(-1, (-1, self.head)).transpose(1, 2)

    def prepare(self, context, length):
        rope = rotary_table(max(context.size(1), length), self.head, context.device)
        key = rotate(self.split(self.k_proj(context)), tuple(t[: context.size(1)] for t in rope))
        return key, self.split(self.v_proj(context)), rope

    def forward(self, x, offset, context):
        k, v, rope = context
        q = rotate(self.split(self.q_proj(x)), tuple(t[offset : offset + x.size(1)] for t in rope))
        return self.output_proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = Norm(3072)
        self.attn = Cross(3072, 8)
        self.x_gate_proj = ops.Linear(3072, 12)
        self.context_gate_proj = ops.Linear(3072, 12)
        self.gate = Cross(12, 1)
        self.gate_proj = ops.Linear(12, 1)

    def prepare(self, context, length):
        return self.attn.prepare(context, length), self.gate.prepare(self.context_gate_proj(context), length)

    def forward(self, x, offset, cache):
        y = self.norm(x)
        gate = self.gate(self.x_gate_proj(y), offset, cache[1])
        return x + self.gate_proj(gate).tanh() * self.attn(y, offset, cache[0])


class CoverGenerator(Generator):
    def __init__(self):
        super().__init__()
        self.peft_layers = nn.ModuleDict()
        self.tag_mlp_layers = nn.ModuleDict()
        for index in range(20, 28):
            layer = nn.Module()
            layer.adaptor = Adaptor()
            layer.cross_attn = Gate()
            self.peft_layers[str(index)] = layer
            tag = nn.Module()
            tag.mlp = ops.Linear(1024, 6144)
            self.tag_mlp_layers[str(index)] = tag

    def controls(self, style, score, length):
        result = {}
        context = None
        for name, layer in self.peft_layers.items():
            mm.throw_exception_if_processing_interrupted()
            update = layer.adaptor(*score)
            context = update if context is None else context + update
            scale, shift = self.tag_mlp_layers[name].mlp(F.silu(style[:, None])).chunk(2, dim=-1)
            result[int(name)] = (scale, shift, layer.cross_attn, layer.cross_attn.prepare(context, length))
        return result


class MuLaCover:
    def __init__(self, path):
        state, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("mulacover") != "v1":
            raise ValueError("Expected converted MuLaCover weights")
        self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        self.style_tokenizer = Tokenizer.from_str(meta["style_tokenizer"])
        with torch.device("meta"):
            encoder = Llama2_(Qwen3_06BConfig(vocab_size=151669), ops=ops)
            prompt = Prompt()
            prompt.qwen_linear = ops.Linear(1024, 3072)
            generator = CoverGenerator()
        self.style = managed(encoder, {k: state.pop("style." + k) for k in encoder.state_dict()})
        self.prompt = managed(prompt, {k: state.pop(k) for k in prompt.state_dict()})
        self.generator = managed(generator, state)

    @torch.inference_mode()
    def generate(self, score, tags, lyrics, seed, seconds, guidance, top_k, temperature):
        tags = tags.strip().lower().removeprefix("<tag>").removesuffix("</tag>").strip()
        tag = self.tokenizer.encode(tags, add_special_tokens=False).ids
        words = self.tokenizer.encode(lyrics.lower(), add_special_tokens=False).ids
        ids = [128021, *tag, 128022, 128025, 0, 128026, 128023, 0, 128024, 128000, *words, 128001]
        count = int(seconds * 12.5)
        style_ids = self.style_tokenizer.encode(tags).ids
        if not tags or not lyrics.strip() or len(style_ids) > 8192 or len(ids) + count > 8192:
            raise ValueError("Use nonempty style and lyrics within the 8192-token context")
        mm.load_models_gpu([self.style])
        x = torch.tensor([style_ids], device=self.style.load_device)
        style = F.normalize(self.style.model(x, dtype=torch.float32)[0][:, -1].float(), dim=-1)
        mm.load_models_gpu([self.prompt])
        pos = len(tag) + 3
        device = self.prompt.load_device
        prompt = self.prompt.model(torch.tensor(ids, device=device), pos + 3, guidance > 1)
        prompt[0, pos] = self.prompt.model.qwen_linear(style.to(device))[0]
        mm.load_models_gpu([self.generator])
        device = self.generator.load_device

        def pair(x):
            return (torch.cat((x, -torch.ones_like(x))) if guidance > 1 else x).to(device)

        model = self.generator.model
        controls = model.controls(pair(style), tuple(pair(s[None]) for s in score), len(ids) + count)
        rng = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)
        return model.generate(prompt.to(device), count, (guidance, top_k, temperature, rng), controls)
