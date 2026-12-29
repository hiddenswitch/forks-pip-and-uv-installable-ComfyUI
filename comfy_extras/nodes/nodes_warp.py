import json
import torch

from comfy.studio import harmony, warp
from comfy.studio.timeline import samples
from comfy_api.latest import ComfyExtension, io
from .nodes_beats import MusicAnalysis
from .nodes_studio import CATEGORY, number


class MusicHarmonyAnalysis(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicHarmonyAnalysis",
            display_name="Estimate Key, Triads and Repeated Phrases",
            category=CATEGORY,
            inputs=[
                io.Audio.Input("audio"),
                MusicAnalysis.Input("grid"),
                io.Int.Input("phrase_bars", default=4, min=1, max=32),
            ],
            outputs=[
                MusicAnalysis.Output(),
                io.String.Output(display_name="key"),
                io.String.Output(display_name="analysis_json"),
            ],
        )

    @classmethod
    def execute(cls, audio, grid, phrase_bars):
        report = harmony.analyze(audio, grid, phrase_bars)
        return io.NodeOutput(report, report["key"], json.dumps(report, indent=2))


class MusicWarp(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicWarp",
            display_name="Stretch, Pitch and Formants",
            category=CATEGORY,
            description="Requires Rubber Band 3. Duration scale above one slows playback. The formant shift is relative to the selected preservation mode.",
            inputs=[
                io.Audio.Input("audio"),
                number("duration_scale", 1, 0.125, 8, 0.001),
                number("semitones", 0, -24, 24, 0.01),
                io.Boolean.Input("preserve_formants", default=True),
                number("formant_semitones", 0, -12, 12, 0.01),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, duration_scale, semitones, preserve_formants, formant_semitones):
        return io.NodeOutput(warp.stretch(audio, duration_scale, semitones, preserve_formants, formant_semitones))


class AlignMusicBeats(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AlignMusicBeats",
            display_name="Align to Another Song",
            category=CATEGORY,
            description="Stretch the shared beat range from the first downbeat. Return silence outside it. Optional pitch shift matches the major or relative major key.",
            inputs=[
                io.Audio.Input("audio"),
                MusicAnalysis.Input("source"),
                MusicAnalysis.Input("destination"),
                io.Boolean.Input("match_key", default=True),
                io.Boolean.Input("preserve_formants", default=True),
            ],
            outputs=[io.Audio.Output(), io.Int.Output(display_name="semitones")],
        )

    @classmethod
    def execute(cls, audio, source, destination, match_key, preserve_formants):
        return io.NodeOutput(*warp.align(audio, source, destination, match_key, preserve_formants))


class MusicLoop(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicLoop",
            display_name="Crossfaded Tempo Loop",
            category=CATEGORY,
            description="Keep a whole beat count. The loop needs extra audio after the end to crossfade into the head.",
            inputs=[
                io.Audio.Input("audio"),
                number("start_seconds", 0, 0, 86400, 0.001),
                number("bpm", 120, 10, 600, 0.01),
                io.Int.Input("beats", default=8, min=1, max=4096),
                number("crossfade_ms", 25, 0.1, 10000),
                MusicAnalysis.Input("grid", optional=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, start_seconds, bpm, beats, crossfade_ms, grid=None):
        rate = audio["sample_rate"]
        wave = samples(audio)
        start = round(rate * start_seconds)
        length = round(60 * rate * beats / bpm)
        n = max(2, round(crossfade_ms * rate / 1000))
        if grid is not None:
            if grid["sample_rate"] != rate or grid["samples"] != wave.size(-1):
                raise ValueError("Loop grid must match the recording")
            marks = grid["downbeats"] or grid["beats"]
            first = next((t for t in marks if t >= start), None)
            if first is None:
                raise ValueError("No beat found after start")
            points = grid["beats"]
            index = points.index(first)
            if index + beats >= len(points):
                raise ValueError("Not enough detected beats to loop")
            span = points[index + beats] - first
            ratio = length / span
            segment = wave[..., first : first + span + round((n + 2) / ratio)]
            anchors = [(points[index + i] - first, round(length * i / beats)) for i in range(1, beats + 1)]
            if segment.shape[-1] <= span:
                raise ValueError("Leave enough audio after the loop")
            wave = warp.stretch({"waveform": segment, "sample_rate": rate}, ratio, 0, False, 0, anchors)["waveform"]
            start = 0
        end = start + length
        if n >= length or end + n > wave.size(-1):
            raise ValueError("Shorten the loop or crossfade to leave room for overlap")
        loop = wave[..., start:end].clone()
        loop[..., :n] = torch.lerp(wave[..., end : end + n], loop[..., :n], torch.linspace(0, 1, n))
        return io.NodeOutput({"sample_rate": rate, "waveform": loop})


class WarpExtension(ComfyExtension):
    async def get_node_list(self):
        return [MusicHarmonyAnalysis, MusicWarp, AlignMusicBeats, MusicLoop]


async def comfy_entrypoint():
    return WarpExtension()
