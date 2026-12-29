import json
import math

import torch

from comfy import audio as audio_ops
from comfy.cmd import folder_paths
from comfy.ldm.audio.beat_this import RATE, BeatTracker, grid
from comfy_api.latest import ComfyExtension, io

BeatModel = io.Custom("BEAT_THIS")
MusicAnalysis = io.Custom("MUSIC_ANALYSIS")


class BeatThisLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="BeatThisLoader",
            display_name="Load Beat This!",
            category="audio/analysis",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[p for p in files if "beat_this" in p.lower() and p.endswith(".safetensors")]
                )
            ],
            outputs=[BeatModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        filename = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(BeatTracker.load(filename))


class DetectMusicBeats(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DetectMusicBeats",
            display_name="Find Beats and Downbeats",
            category="audio/analysis",
            description="Track one recording. The grid contains source sample positions. BPM is estimated from median beat spacing. Zero means insufficient evidence.",
            inputs=[BeatModel.Input("model"), io.Audio.Input("audio")],
            outputs=[
                MusicAnalysis.Output(),
                io.Float.Output(display_name="BPM"),
                io.Int.Output(display_name="beats per bar"),
                io.String.Output(display_name="grid JSON"),
            ],
        )

    @classmethod
    def execute(cls, model, audio):
        wave, rate = audio["waveform"], audio["sample_rate"]
        if wave.ndim != 3 or wave.size(0) != 1 or not wave.size(1) or rate <= 0 or wave.size(-1) < rate:
            raise ValueError("Beat detection needs one recording at least one second long")
        mono = audio_ops.resample(
            wave[0].float().cpu().mean(0),
            rate,
            RATE,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        )
        analysis = grid(model.predict(mono), rate, wave.size(-1))
        return io.NodeOutput(analysis, analysis["bpm"], analysis["beats_per_bar"], json.dumps(analysis))


class MusicBeatSlice(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicBeatSlice",
            display_name="Slice Audio by Beat or Bar",
            category="audio/editing",
            inputs=[
                io.Audio.Input("audio"),
                MusicAnalysis.Input("analysis"),
                io.Combo.Input("unit", options=["beat", "bar"]),
                io.Int.Input(
                    "first",
                    default=1,
                    min=1,
                    max=1000000,
                    tooltip="One-based index of the first detected beat or downbeat to keep.",
                ),
                io.Int.Input("count", default=4, min=1, max=1000000),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, analysis, unit, first, count):
        if audio["sample_rate"] != analysis["sample_rate"] or audio["waveform"].size(-1) != analysis["samples"]:
            raise ValueError("Connect a grid from the same recording or an aligned stem")
        points = analysis["beats" if unit == "beat" else "downbeats"]
        end = first - 1 + count
        if first < 1 or count < 1 or end >= len(points):
            raise ValueError("The grid must contain both the start and end boundary of the requested slice")
        return io.NodeOutput(
            {
                "waveform": audio["waveform"][..., points[first - 1] : points[end]].contiguous(),
                "sample_rate": audio["sample_rate"],
            }
        )


class MusicClickTrack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicClickTrack",
            display_name="Render Beat Click Track",
            category="audio/analysis",
            inputs=[MusicAnalysis.Input("analysis")],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, analysis):
        rate = analysis["sample_rate"]
        click = torch.zeros(analysis["samples"])
        t = torch.arange(max(1, round(rate * 0.045))) / rate
        pulses = [(2 * math.pi * freq * t).sin() * torch.exp(-110 * t) * 0.35 for freq in (1000, 1600)]
        accents = set(analysis["downbeats"])
        for start in analysis["beats"]:
            region = click[start : start + len(t)]
            region += pulses[int(start in accents)][: region.numel()]
        return io.NodeOutput({"waveform": click[None, None], "sample_rate": rate})


class BeatExtension(ComfyExtension):
    async def get_node_list(self):
        return [BeatThisLoader, DetectMusicBeats, MusicBeatSlice, MusicClickTrack]


async def comfy_entrypoint():
    return BeatExtension()
