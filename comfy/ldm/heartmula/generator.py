"""HeartMuLa 3B text and audio frame generation."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from ... import model_management as mm, utils
from ...ops import manual_cast as ops
from ..audio.managed import managed

VOCAB = 8197


def rotary_table(length, head, device):
    freqs = 1 / (500000 ** (torch.arange(0, head, 2).float() / head))
    # Llama 3.2 frequency ramp between wavelengths 2048 and 8192.
    smooth = ((8192 / (2 * math.pi / freqs) - 1) / 3).clamp(0, 1)
    phase = torch.outer(torch.arange(length).float(), (1 - smooth) * freqs / 32 + smooth * freqs).to(device)
    return phase.cos(), phase.sin()


class Norm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(width))

    def forward(self, x):
        full = x.float()
        return (full * torch.rsqrt(full.square().mean(-1, keepdim=True) + 1e-5)).to(x) * self.scale.to(x)


def rotate(y, rope):
    cos, sin = rope
    a, b = y.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(-2).to(y)


class Layer(nn.Module):
    def __init__(self, width, heads, kv, hidden):
        super().__init__()
        self.groups = heads // kv
        self.head = width // heads
        self.sa_norm = Norm(width)
        self.mlp_norm = Norm(width)
        self.attn = nn.Module()
        self.attn.q_proj = ops.Linear(width, width, bias=False)
        self.attn.k_proj = ops.Linear(width, kv * self.head, bias=False)
        self.attn.v_proj = ops.Linear(width, kv * self.head, bias=False)
        self.attn.output_proj = ops.Linear(width, width, bias=False)
        self.mlp = nn.Module()
        self.mlp.w1 = ops.Linear(width, hidden, bias=False)
        self.mlp.w2 = ops.Linear(hidden, width, bias=False)
        self.mlp.w3 = ops.Linear(width, hidden, bias=False)

    def forward(self, x, offset, rope, cache, causal=True):
        def split(y):
            return y.unflatten(-1, (-1, self.head)).transpose(1, 2)

        y = self.sa_norm(x)
        q = rotate(split(self.attn.q_proj(y)), rope)
        end = offset + x.size(1)
        cache[0, :, :, offset:end] = rotate(split(self.attn.k_proj(y)), rope)
        cache[1, :, :, offset:end] = split(self.attn.v_proj(y))
        k, v = cache[:, :, :, :end].repeat_interleave(self.groups, dim=2).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal and offset == 0)
        x = x + self.attn.output_proj(out.transpose(1, 2).flatten(2))
        y = self.mlp_norm(x)
        return x + self.mlp.w2(F.silu(self.mlp.w1(y)) * self.mlp.w3(y))


class Transformer(nn.Module):
    def __init__(self, depth, heads, kv, width=3072, hidden=8192):
        super().__init__()
        self.head = width // heads
        self.kv = kv
        self.layers = nn.ModuleList(Layer(width, heads, kv, hidden) for _ in range(depth))
        self.norm = Norm(width)

    def buffers_for(self, example, length):
        cache = example.new_empty(len(self.layers), 2, example.shape[0], self.kv, length, self.head)
        return cache, rotary_table(length, self.head, example.device)

    def forward(self, x, offset, buffers, controls=None, causal=True):
        cache, table = buffers
        rope = tuple(t[offset : offset + x.size(1)] for t in table)
        for index, (layer, kv) in enumerate(zip(self.layers, cache)):
            control = controls.get(index) if controls else None
            if control is not None:
                x = x * (1 + control[0]) + control[1]
            x = layer(x, offset, rope, kv, causal)
            if control is not None:
                x = control[2](x, offset, control[3])
        return self.norm(x[:, -1] if causal else x)


class Prompt(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_embeddings = ops.Embedding(128256, 3072)
        self.unconditional_text_embedding = ops.Embedding(1, 3072)
        self.muq_linear = ops.Linear(512, 3072)

    def forward(self, tokens, position, guided):
        x = self.text_embeddings(tokens)
        x[position] = self.muq_linear(x.new_zeros(1, 512))[0]
        if guided:
            null = self.unconditional_text_embedding(tokens.new_zeros(1))
            return torch.stack((x, null.expand_as(x)))
        return x[None]


def choose(logits, guidance, top_k, temperature, generator):
    if guidance > 1:
        cond, null = logits.chunk(2)
        logits = null + (cond - null) * guidance
    if top_k == 1:
        return logits.argmax(-1, keepdim=True)
    scores = logits / temperature
    threshold = scores.topk(top_k).values[:, -1:]
    probs = scores.masked_fill(scores < threshold, -torch.inf).log_softmax(-1).softmax(-1)
    noise = torch.empty_like(probs, device=generator.device).exponential_(generator=generator)
    return (probs / noise.to(probs.device)).argmax(-1, keepdim=True)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Transformer(28, 24, 8)
        self.decoder = Transformer(3, 8, 4)
        self.audio_embeddings = ops.Embedding(VOCAB * 8, 3072)
        self.projection = ops.Linear(3072, 3072, bias=False)
        self.codebook0_head = ops.Linear(3072, VOCAB, bias=False)
        self.audio_head = nn.Parameter(torch.empty(7, 3072, VOCAB))

    def frame(self, x, offset, global_cache, local_cache, sampling, controls=None):
        h = self.backbone(x, offset, global_cache, controls)
        token = choose(self.codebook0_head(h), *sampling)
        tokens = [token]
        local = h[:, None]
        for i in range(7):
            embedding = self.audio_embeddings(token + i * VOCAB).expand(len(x), -1, -1)
            local = torch.cat((local, embedding), 1) if i == 0 else embedding
            hidden = self.decoder(self.projection(local), 0 if i == 0 else i + 1, local_cache)
            token = choose(hidden @ self.audio_head[i].to(hidden), *sampling)
            tokens.append(token)
        return torch.cat(tokens, 1)

    def generate(self, x, count, sampling, controls=None):
        global_cache = self.backbone.buffers_for(x, count + x.size(1))
        local_cache = self.decoder.buffers_for(x, 8)
        progress = utils.ProgressBar(count)
        offset = 0
        frames = []
        indices = torch.arange(8, device=x.device) * VOCAB
        for _ in range(count):
            mm.throw_exception_if_processing_interrupted()
            row = self.frame(x, offset, global_cache, local_cache, sampling, controls)
            if (row >= 8192).any():
                break
            frames.append(row)
            offset += x.size(1)
            x = self.audio_embeddings(row + indices).sum(1, keepdim=True).expand(len(x), -1, -1)
            progress.update(1)
        if not frames:
            raise ValueError("HeartMuLa stopped before generating an audio frame")
        return torch.cat(frames).T.contiguous().cpu()


class HeartMuLa:
    def __init__(self, path):
        data, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("heartmula") != "3b-hny":
            raise ValueError("Expected converted HeartMuLa 3B Happy New Year weights")
        self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        with torch.device("meta"):
            prompt = Prompt()
            generator = Generator()
        self.prompt = managed(prompt, {k: data.pop(k) for k in prompt.state_dict()})
        self.generator = managed(generator, data)

    def encode(self, text):
        ids = self.tokenizer.encode(text.lower()).ids
        if not ids or ids[0] != 128000:
            ids.insert(0, 128000)
        if ids[-1] != 128001:
            ids.append(128001)
        return ids

    @torch.inference_mode()
    def generate(self, tags, lyrics, seed, seconds, guidance, top_k, temperature):
        tags = tags.lower().removeprefix("<tag>").removesuffix("</tag>")
        style = self.encode(f"<tag>{tags}</tag>")
        ids = style + [0] + self.encode(lyrics)
        count = int(seconds * 12.5)
        if len(ids) + count > 8192:
            raise ValueError("Shorten the prompt or requested duration to fit 8192 tokens")
        mm.load_models_gpu([self.prompt])
        prompt = self.prompt.model(torch.tensor(ids, device=self.prompt.load_device), len(style), guidance > 1)
        mm.load_models_gpu([self.generator])
        device = self.generator.load_device
        rng = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(seed)
        return self.generator.model.generate(prompt.to(device), count, (guidance, top_k, temperature, rng))
