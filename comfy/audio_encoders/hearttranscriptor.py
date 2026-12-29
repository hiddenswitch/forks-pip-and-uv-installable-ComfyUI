"""Offline HeartTranscriptor with a shared Whisper encoder and cached text decoder."""

import json

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from .. import audio, model_management as mm, utils
from ..ldm.audio.managed import managed
from ..ops import manual_cast as ops
from .whisper import AudioEncoder, EncoderLayer, MultiHeadAttention, WhisperFeatureExtractor

STAMP = 50364
END = 50257


def attend(layer, x, memory, cache):
    def split(tensor):
        return tensor.view(1, -1, layer.n_heads, layer.d_k).transpose(1, 2)

    query = split(layer.q_proj(x))
    if memory is None or layer not in cache:
        source = x if memory is None else memory
        key, value = split(layer.k_proj(source)), split(layer.v_proj(source))
        if layer in cache:
            prev_key, prev_value = cache[layer]
            key = torch.cat((prev_key, key), dim=2)
            value = torch.cat((prev_value, value), dim=2)
        cache[layer] = (key, value)
    key, value = cache[layer]
    if layer in cache.get("heads", {}) and query.size(2) == 1:
        heads, attention = cache["heads"][layer]
        scores = (query[0, heads] @ key[0, heads].transpose(-1, -2)) * (layer.d_k**-0.5)
        attention.append(scores.softmax(-1))
    result = F.scaled_dot_product_attention(query, key, value, is_causal=memory is None and x.size(1) > 1)
    return layer.out_proj(result.transpose(1, 2).flatten(2))


class DecoderLayer(EncoderLayer):
    def __init__(self, width, heads):
        super().__init__(width, heads, width * 4, operations=ops)
        self.encoder_attn = MultiHeadAttention(width, heads, operations=ops)
        self.encoder_attn_layer_norm = ops.LayerNorm(width)

    def step(self, x, memory, cache):
        x = x + attend(self.self_attn, self.self_attn_layer_norm(x), None, cache)
        x = x + attend(self.encoder_attn, self.encoder_attn_layer_norm(x), memory, cache)
        return x + self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))


class Decoder(nn.Module):
    def __init__(self, width=1024, heads=16, depth=24, vocab=51865):
        super().__init__()
        self.embed_tokens = ops.Embedding(vocab, width)
        self.embed_positions = ops.Embedding(448, width)
        self.layers = nn.ModuleList(DecoderLayer(width, heads) for _ in range(depth))
        self.layer_norm = ops.LayerNorm(width)

    def forward(self, tokens, offset, memory, cache):
        ids = torch.tensor([tokens], device=memory.device)
        positions = torch.arange(offset, offset + len(tokens), device=memory.device)
        x = self.embed_tokens(ids) + self.embed_positions(positions)
        for layer in self.layers:
            x = layer.step(x, memory, cache)
        return F.linear(self.layer_norm(x[:, -1]), self.embed_tokens.weight.to(x))[0]


def alignment_frames(weights):
    """Trace the minimum-cost monotone path across the selected Whisper heads."""
    std, mean = torch.std_mean(weights, dim=1, keepdim=True, unbiased=False)
    weights = (weights - mean) / std.clamp_min(1e-12)
    if weights.size(-1) > 3:
        weights = F.pad(weights, (3, 3), mode="reflect").unfold(-1, 7, 1).median(-1).values
    matrix = -weights.mean(0).cpu().double().numpy()
    rows, cols = matrix.shape
    costs = np.full((rows + 1, cols + 1), np.inf)
    costs[0, 0] = 0
    trace = np.zeros_like(costs, dtype=np.uint8)
    for i, row in enumerate(matrix, 1):
        prev = costs[i - 1]
        curr = costs[i]
        for j, value in enumerate(row, 1):
            diagonal, above, left = prev[j - 1], prev[j], curr[j - 1]
            if diagonal < above and diagonal < left:
                curr[j] = diagonal + value
            elif above < diagonal and above < left:
                curr[j] = above + value
                trace[i, j] = 1
            else:
                curr[j] = left + value
                trace[i, j] = 2
    starts = [0] * rows
    i, j = rows, cols
    while i and j:
        starts[i - 1] = j - 1
        step = int(trace[i, j])
        i -= int(step != 2)
        j -= int(step != 1)
    return starts


def aligned_words(tokens, times, tokenizer, rate, start, stop):
    """Group UTF-8 token pieces on space boundaries, preserving unspaced scripts."""
    groups = []
    pending = []
    for index, token in enumerate(tokens):
        if token >= END:
            continue
        if not pending:
            onset = start + round(times[index] * rate / 50)
        pending.append(token)
        text = tokenizer.decode(pending)
        if "\ufffd" in text:
            continue
        pending = []
        if not text.strip():
            continue
        if not groups or text[0].isspace() or ord(text[0]) >= 0x3000:
            groups.append({"start": min(stop - 1, onset), "text": text.strip()})
        else:
            groups[-1]["text"] += text
    for index, word in enumerate(groups):
        word["end"] = groups[index + 1]["start"] if index + 1 < len(groups) else stop
    return groups


def next_token(scores, tokens, config):
    scores[STAMP - 1] = -torch.inf
    scores[config["suppress_tokens"]] = -torch.inf
    if not tokens:
        scores[config["begin_suppress_tokens"]] = -torch.inf
        scores[:STAMP] = -torch.inf
        scores[STAMP + config["max_initial_timestamp_index"] + 1 :] = -torch.inf
    else:
        closing = tokens[-1] >= STAMP and len(tokens) > 1 and tokens[-2] < STAMP
        if closing:
            scores[:END] = -torch.inf
        elif tokens[-1] >= STAMP:
            scores[STAMP:] = -torch.inf
        last = next((value for value in reversed(tokens) if value >= STAMP), None)
        if last is not None:
            scores[STAMP : last + int(not closing)] = -torch.inf
    text = scores[:STAMP]
    stamps = scores[STAMP:]
    return torch.where(stamps.logsumexp(0) > text.max(), stamps.argmax() + STAMP, text.argmax()).item()


def segments(tokens, tokenizer, rate, start, stop):
    position = start
    words = []
    for token in [*tokens, END]:
        if token < END:
            words.append(token)
            continue
        if token < STAMP and token != END:
            continue
        boundary = stop if token == END else min(stop, start + round((token - STAMP) * rate / 50))
        if words and position < boundary:
            text = tokenizer.decode(words).strip()
            if text:
                yield {"start": position, "end": boundary, "text": text, "window_end": token == END}
        words = []
        position = boundary


def lrc_line(segment, rate):
    minutes, centis = divmod(round(segment["start"] * 100 / rate), 6000)
    return f"[{minutes:02d}:{centis // 100:02d}.{centis % 100:02d}]{segment['text']}"


class HeartTranscriptor:
    def __init__(self, path):
        state, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("hearttranscriptor") != "oss":
            raise ValueError("Expected a converted HeartTranscriptor-oss checkpoint")
        self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        self.config = json.loads(meta["generation"])
        self.languages = {k[2:-2]: v for k, v in self.config["lang_to_id"].items()}
        self.features = WhisperFeatureExtractor(n_mels=80)
        with torch.device("meta"):
            model = nn.Module()
            model.encoder = AudioEncoder(n_mels=80, n_state=1024, n_head=16, n_layer=24, operations=ops)
            model.decoder = Decoder()
        self.patcher = managed(model, state)

    def decode(self, memory, language, frames=1500):
        decoder = self.patcher.model.decoder
        start = self.config["decoder_start_token_id"]
        if language == "auto":
            logits = decoder([start], 0, memory, {})
            language = list(self.languages)[logits[list(self.languages.values())].argmax().item()]
        if language not in self.languages:
            raise ValueError(f"Unknown Whisper language code {language}")
        prompt = [start, self.languages[language], self.config["task_to_id"]["transcribe"]]
        heads = {}
        for layer, head in self.config["alignment_heads"]:
            heads.setdefault(decoder.layers[layer].encoder_attn, ([], []))[0].append(head)
        cache = {"heads": heads}
        tokens = []
        for index in range(448 - len(prompt)):
            mm.throw_exception_if_processing_interrupted()
            scores = decoder(
                prompt if not tokens else tokens[-1:], 0 if not tokens else len(prompt) + index - 1, memory, cache
            )
            token = next_token(scores, tokens, self.config)
            if token == END:
                break
            tokens.append(token)
        times = []
        if tokens:
            weights = torch.cat([torch.cat(parts, dim=1) for _, parts in heads.values()])
            times = alignment_frames(weights[..., :frames])
            times.extend([times[-1]] * (len(tokens) - len(times)))
        return tokens, language, times

    @torch.inference_mode()
    def transcribe(self, waveform, rate, language):
        if waveform.ndim != 3 or waveform.size(0) != 1 or not waveform.numel() or rate <= 0:
            raise ValueError("Expected one nonempty recording and a positive sample rate")
        mono = audio.resample(waveform.float().cpu().mean(1, keepdim=True), rate, 16000)
        mm.load_models_gpu([self.patcher])
        result = []
        words = []
        progress = utils.ProgressBar((mono.size(-1) + 479999) // 480000)
        for offset in range(0, mono.size(-1), 480000):
            mm.throw_exception_if_processing_interrupted()
            window = mono[..., offset : offset + 480000]
            if window.abs().max() > 0:
                features = self.features(window).to(self.patcher.load_device)
                memory = self.patcher.model.encoder(features)[0]
                tokens, language, times = self.decode(memory, language, max(1, window.size(-1) // 320))
                start = offset * rate // 16000
                stop = min(waveform.size(-1), start + 30 * rate)
                result.extend(segments(tokens, self.tokenizer, rate, start, stop))
                words.extend(aligned_words(tokens, times, self.tokenizer, rate, start, stop))
            progress.update(1)
        return {
            "sample_rate": rate,
            "samples": waveform.size(-1),
            "language": language,
            "segments": result,
            "words": words,
        }
