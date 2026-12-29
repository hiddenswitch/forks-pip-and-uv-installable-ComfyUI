"""Instruction-guided stereo mastering with SonicMaster."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from ... import audio as audio_ops, model_management as mm, utils
from ...ops import manual_cast as ops
from ...text_encoders.t5 import T5
from ..flux.model import Flux
from .autoencoder import AudioOobleckVAE
from .embedders import TimePositionalEmbedding
from .managed import managed

RATE = 44100
WINDOW = 30 * RATE
HOP = 20 * RATE
TEXT_CONFIG = dict(
    num_layers=24,
    d_model=1024,
    d_kv=64,
    num_heads=16,
    d_ff=2816,
    dense_act_fn="gelu_pytorch_tanh",
    is_gated_act=True,
    model_type="t5",
    vocab_size=32128,
)


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.duration = TimePositionalEmbedding(256, 1024)
        self.fc_text = nn.Sequential(ops.Linear(1024, 1024), nn.ReLU())
        self.fc_text_audio = nn.Sequential(ops.Linear(2048, 1024), nn.ReLU())
        self.audio_cond = nn.Sequential(
            ops.Conv1d(64, 128, 5, 2, 2),
            nn.ReLU(),
            ops.Conv1d(128, 256, 5, 2, 2),
            nn.ReLU(),
            ops.Conv1d(256, 512, 7, 2, 3),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            ops.Linear(512, 1024),
            nn.ReLU(),
        )
        self.transformer = Flux(
            in_channels=64,
            out_channels=64,
            vec_in_dim=1024,
            context_in_dim=1024,
            hidden_size=1024,
            mlp_ratio=4,
            num_heads=8,
            depth=6,
            depth_single_blocks=18,
            axes_dim=[16, 56, 56],
            theta=10000,
            patch_size=1,
            qkv_bias=True,
            guidance_embed=False,
            txt_ids_dims=[],
            operations=ops,
            dtype=torch.float32,
        )

    def forward(self, x, text, mask, previous, steps, guidance, progress):
        batch = text.shape[0]
        context = self.fc_text(text.masked_fill(~mask[..., None], float("nan")).nanmean(dim=1))
        carry = torch.zeros_like(context)
        if previous is not None:
            carry[-1:] = self.audio_cond(previous[:, :, :215])
        pooled = self.fc_text_audio(torch.cat((context, carry), 1))
        duration = self.duration(text.new_ones(batch))
        text = torch.cat((text, duration[:, None]), 1)
        txt_ids = text.new_zeros(batch, text.shape[1], 3)
        img_ids = torch.arange(x.shape[1], device=x.device).view(1, -1, 1).expand(batch, -1, 3).float()
        times = torch.linspace(1, 0, steps + 1)
        dt = times[0] - times[1]
        for t in times[:-1].to(x.device):
            mm.throw_exception_if_processing_interrupted()
            delta = self.transformer.forward_orig(x.expand(batch, -1, -1), img_ids, text, txt_ids, t.view(1), pooled)
            if batch == 2:
                base, positive = delta.chunk(2)
                delta = base + guidance * (positive - base)
            x = x + dt * delta
            progress.update(1)
        return x


def stitch(output, chunk, start, previous_end):
    end = min(output.shape[-1], start + chunk.shape[-1])
    overlap = max(0, min(previous_end, end) - start)
    if overlap:
        weight = torch.linspace(0, 1, overlap)
        output[..., start : start + overlap].lerp_(chunk[..., :overlap], weight)
    output[..., start + overlap : end] = chunk[..., overlap : end - start]
    return end


class SonicMaster:
    def __init__(self, path):
        weights, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("sonicmaster") != "1":
            raise ValueError("Expected converted SonicMaster weights")
        self.tokenizer = Tokenizer.from_str(meta["tokenizer"])
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        with torch.device("meta"):
            models = {
                "text_encoder": T5(TEXT_CONFIG, torch.float32, "meta", ops),
                "flow": Flow(),
                "vae": AudioOobleckVAE(sample_latent=False),
            }
        for name, module in models.items():
            state = {k.removeprefix(name + "."): v for k, v in weights.items() if k.startswith(name + ".")}
            setattr(self, name, managed(module, state))

    def encode(self, instruction, guidance):
        prompts = ["", instruction] if guidance > 1 else [instruction]
        ids = [self.tokenizer.encode(p).ids for p in prompts]
        length = max(map(len, ids))
        if length > 64:
            raise ValueError("Use at most 64 tokens for the mastering instruction")
        mm.load_models_gpu([self.text_encoder])
        tokens = torch.tensor([row + [0] * (length - len(row)) for row in ids], device=self.text_encoder.load_device)
        mask = tokens != 0
        return self.text_encoder.model(tokens, mask)[0], mask

    @torch.inference_mode()
    def master(self, audio, instruction, steps, guidance, mix):
        wave = audio["waveform"].cpu().float()
        if wave.shape[1] not in (1, 2) or not wave.shape[-1]:
            raise ValueError("Expected nonempty mono or stereo audio")
        if not mix:
            return audio
        wave = audio_ops.resample(wave, audio["sample_rate"], RATE).expand(-1, 2, -1)
        text, mask = self.encode(instruction, guidance)
        count = math.ceil(wave.shape[-1] / HOP)
        progress = utils.ProgressBar(len(wave) * steps * count)
        output = torch.empty_like(wave)
        for source, target in zip(wave, output):
            end = 0
            previous = None
            for start in range(0, wave.shape[-1], HOP):
                mm.throw_exception_if_processing_interrupted()
                sample = source[None, :, start : start + WINDOW]
                mm.load_models_gpu([self.vae], memory_required=5 * 1024**3)
                z = self.vae.model.encode(F.pad(sample, (0, WINDOW - sample.shape[-1])).to(self.vae.load_device))
                mm.load_models_gpu([self.flow])
                device = self.flow.load_device
                out = self.flow.model(
                    z.transpose(1, 2).to(device), text.to(device), mask.to(device), previous, steps, guidance, progress
                )
                mm.load_models_gpu([self.vae], memory_required=5 * 1024**3)
                decoded = self.vae.model.decode(out.transpose(1, 2).to(self.vae.load_device))
                end = stitch(target, decoded[0].cpu(), start, end)
                if start + HOP < wave.shape[-1]:
                    previous = self.vae.model.encode(decoded[..., -10 * RATE :].clamp(-1, 1)).to(device)
        return {"waveform": wave.lerp(output, mix), "sample_rate": RATE}
