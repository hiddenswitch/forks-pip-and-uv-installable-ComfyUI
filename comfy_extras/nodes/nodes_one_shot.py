import math

import torch

from comfy.audio import resample
from comfy_api.latest import ComfyExtension, io


class MusicOneShot(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicOneShot",
            display_name="Align One-Shot Attack",
            category="audio/studio",
            description="Find the first threshold crossing relative to peak. Trim excess silence and place the retained lead-in before the cue. Connect start_sample to a clip in sample units.",
            inputs=[
                io.Audio.Input("audio"),
                io.Int.Input("sample_rate", default=48000, min=8000, max=192000),
                io.Float.Input("cue_sample", default=0, min=0, max=2**40, step=1),
                io.Float.Input("threshold_db", default=-24, min=-96, max=0, step=0.5),
                io.Float.Input("preroll_ms", default=80, min=0, max=5000, step=0.1),
            ],
            outputs=[
                io.Audio.Output(),
                io.Float.Output(display_name="start_sample"),
                io.Float.Output(display_name="detected_seconds"),
            ],
        )

    @classmethod
    def execute(cls, audio, sample_rate, cue_sample, threshold_db, preroll_ms):
        wave = audio["waveform"]
        if wave.ndim != 3 or wave.size(0) != 1 or wave.size(1) not in (1, 2) or not wave.size(2):
            raise ValueError("Supply one mono or stereo effect")
        wave = resample(wave.detach().float().cpu(), audio["sample_rate"], sample_rate, lowpass_filter_width=64)
        envelope = wave[0].abs().amax(dim=0)
        peak = envelope.max().item()
        if not math.isfinite(peak) or not peak:
            raise ValueError("No finite audible attack")
        hit = int((envelope >= peak * 10 ** (threshold_db / 20)).to(torch.int8).argmax())
        cue = round(cue_sample)
        lead = min(hit, cue, round(preroll_ms * sample_rate / 1000))
        return io.NodeOutput(
            {"waveform": wave[..., hit - lead :].contiguous(), "sample_rate": sample_rate},
            float(cue - lead),
            hit / sample_rate,
        )


class OneShotExtension(ComfyExtension):
    async def get_node_list(self):
        return [MusicOneShot]


async def comfy_entrypoint():
    return OneShotExtension()
