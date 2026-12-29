"""MuScriptor Large. Causal audio prefix and five-second MT3 decoding with carried ties."""

import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management as mm, utils
from ...model_patcher import get_model_patcher_class
from ...ops import manual_cast as ops

RATE = 16000
SEGMENT = 5 * RATE
LIMIT = 2000
VOCAB = 1395
EOS = 1
SHIFT = 3
PITCH = 1004
VELOCITY = 1132
TIE = 1134
PROGRAM = 1135
DRUM = 1265


class AudioPrefix(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("window", torch.empty(2048))
        self.register_buffer("fb", torch.empty(1025, 512))
        self.output_proj = ops.Linear(512, width)
        self.instrument_group = ops.Embedding(1001, width)
        self.dataset_name = ops.Embedding(5, width)

    def forward(self, audio):
        spectrum = torch.stft(audio, 2048, 160, window=self.window, return_complex=True)
        mel = spectrum.abs().transpose(1, 2) @ self.fb
        encoded = self.output_proj((mel + 1e-6).log())
        encoded[:, -1] = 0
        null = torch.ones((len(audio), 1), device=audio.device, dtype=torch.long)
        return torch.cat((encoded, self.dataset_name(null), self.instrument_group(null)), dim=1)


class CausalLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = ops.LayerNorm(width)
        self.norm2 = ops.LayerNorm(width)
        self.qkv = ops.Linear(width, width * 3, bias=False)
        self.out = ops.Linear(width, width, bias=False)
        self.linear1 = ops.Linear(width, 4 * width, bias=False)
        self.linear2 = ops.Linear(4 * width, width, bias=False)

    def forward(self, x, cache, offset):
        q, k, v = self.qkv(self.norm1(x)).unflatten(-1, (3, -1, 64)).unbind(2)
        end = offset + x.size(1)
        cache[0, :, offset:end] = k
        cache[1, :, offset:end] = v
        keys, values = cache[:, :, :end].transpose(2, 3).unbind(0)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), keys, values, is_causal=offset == 0)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class TokenDecoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.emb = ops.Embedding(VOCAB + 1, width)
        self.layers = nn.ModuleList(CausalLayer(width) for _ in range(depth))
        self.out_norm = ops.LayerNorm(width)
        self.linear = ops.Linear(width, VOCAB, bias=False)

    def forward(self, tokens, prefix, positions, cache, offset):
        x = self.emb(tokens)
        if offset == 0:
            x = torch.cat((prefix, x), 1)
        x = x + positions[:, offset : offset + x.size(1)]
        for layer, kv in zip(self.layers, cache):
            x = layer(x, kv, offset)
        return self.linear(self.out_norm(x[:, -1:]))

    def generate(self, prefix, prompt, limit=LIMIT):
        device = prefix.device
        width = prefix.size(-1)
        length = prefix.size(1) + limit
        phase = torch.arange(length, device=device)[:, None] / (
            10000.0 ** (torch.arange(width // 2, device=device, dtype=torch.float32) / (width // 2 - 1))
        )
        positions = torch.cat((phase.cos(), phase.sin()), 1).unsqueeze(0)
        cache = prefix.new_empty(len(self.layers), 2, 1, length, width // 64, 64)
        tokens = torch.tensor([[VOCAB, *prompt]], device=device)
        generated = list(prompt)
        offset = 0
        while len(generated) < limit:
            if len(generated) % 16 == 0:
                mm.throw_exception_if_processing_interrupted()
            logits = self(tokens, prefix, positions, cache, offset)
            offset += tokens.size(1) + (prefix.size(1) if offset == 0 else 0)
            tokens = logits.argmax(-1)
            token = tokens.item()
            if token == EOS:
                break
            generated.append(token)
        return generated


def managed(module, state):
    module.load_state_dict(state, strict=True, assign=True)
    module.eval().requires_grad_(False)
    patcher = get_model_patcher_class()(
        module, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device()
    )
    mm.archive_model_dtypes(module)
    return patcher


class MuScriptor:
    def __init__(self, path):
        state = utils.load_torch_file(path, safe_load=True)
        prefix = {}
        decoder = {}
        for key, value in state.items():
            if key.startswith("condition_provider.conditioners."):
                key = key.split(".", 2)[2].replace(".embed.", ".").removeprefix("self_wav.")
                prefix[key.split(".")[-1] if "mel_spec_transform" in key else key] = value
            else:
                key = key.removeprefix("transformer.").replace("emb.0.", "emb.").replace("linears.0.", "linear.")
                key = key.replace("self_attn.in_proj_weight", "qkv.weight").replace("self_attn.out_proj.", "out.")
                decoder[key] = value
        if "emb.weight" not in decoder or decoder["emb.weight"].shape != (VOCAB + 1, 1536):
            raise ValueError("Expected MuScriptor Large weights")
        with torch.device("meta"):
            encoder = AudioPrefix(1536)
            model = TokenDecoder(1536, 48)
        self.encoder = managed(encoder, prefix)
        self.decoder = managed(model, decoder)

    @torch.inference_mode()
    def chunks(self, mono):
        mm.load_models_gpu([self.encoder])
        windows = F.pad(mono, (0, (-mono.numel()) % SEGMENT)).view(-1, SEGMENT)
        features = []
        for batch in windows.split(8):
            mm.throw_exception_if_processing_interrupted()
            features.append(self.encoder.model(batch.to(self.encoder.load_device)).cpu())
        mm.load_models_gpu([self.decoder])
        return torch.cat(features)

    @torch.inference_mode()
    def transcribe(self, mono, rate, samples, bpm):
        features = self.chunks(mono)
        decoder = self.decoder
        score = Performance(rate, samples, bpm)
        progress = utils.ProgressBar(len(features))
        for index, feature in enumerate(features):
            prompt = score.ties() if index else []
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=decoder.load_device.type == "cuda"):
                tokens = decoder.model.generate(feature[None].to(decoder.load_device), prompt)
            score.consume(tokens, index)
            progress.update(1)
        return score.finish()


class Performance:
    def __init__(self, rate, samples, bpm):
        self.score = dict(sample_rate=rate, samples=samples, bpm=bpm, program=0, notes=[])
        self.active = {}

    def ties(self):
        result = []
        last = None
        for program, key in sorted(self.active):
            if program != last:
                result.append(PROGRAM + program)
                last = program
            result.append(PITCH + key)
        return [*result, TIE]

    def note(self, key, start, end):
        program, pitch = key
        rate = self.score["sample_rate"]
        begin = round(start * rate / 100)
        stop = min(self.score["samples"], round(max(end, start + 1) * rate / 100))
        if begin < stop:
            self.score["notes"].append(dict(start=begin, end=stop, pitch=pitch, velocity=100, program=program))

    def consume(self, tokens, index):
        clock = base = index * 500
        program = velocity = None
        header = True
        held = set()
        for token in tokens:
            if header and token == TIE:
                for key in self.active.keys() - held:
                    self.note(key, self.active.pop(key), base)
                header = False
            elif SHIFT <= token < PITCH:
                if header:
                    break
                if token != SHIFT:
                    clock = base + token - SHIFT
            elif PROGRAM <= token < DRUM:
                program = token - PROGRAM
            elif PITCH <= token < VELOCITY and program is not None:
                key = program, token - PITCH
                if header:
                    held.add(key)
                elif velocity is not None and clock < base + 500:
                    if key in self.active:
                        self.note(key, self.active.pop(key), clock)
                    if velocity:
                        self.active[key] = clock
            elif not header and VELOCITY <= token < TIE:
                velocity = token - VELOCITY
            elif not header and DRUM <= token < DRUM + 128 and clock < base + 500:
                self.note((128, token - DRUM), clock, clock + 1)
        if header:
            for key, start in self.active.items():
                self.note(key, start, base)
            self.active.clear()

    def finish(self):
        for key, start in self.active.items():
            self.note(key, start, start + 1)
        self.score["notes"].sort(key=lambda event: (event["start"], event["program"], event["pitch"]))
        return self.score
