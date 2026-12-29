import json

from comfy import audio as audio_ops
from comfy.cmd import folder_paths
from comfy.ldm.soulx.pipeline import SoulX
from comfy.ldm.soulx.model import RATE
from comfy.ldm.soulx.score import from_midi
from comfy_api.latest import ComfyExtension, io
from .nodes_midi import Midi

Model = io.Custom("SOULX_SVS")


class SoulXScoreLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="SoulXScoreLoader",
            display_name="Load SoulX-Singer SVS",
            category="audio/vocals",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[f for f in files if "soulx_svs" in f.lower() and f.endswith(".safetensors")]
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(SoulX(folder_paths.get_full_path_or_raise("audio_encoders", model_name), "svs"))


class SoulXMidiScore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SoulXMidiScore",
            display_name="MIDI and Phonemes to SoulX Score",
            category="audio/vocals",
            description="One syllable per note. Use _ to extend the previous syllable to a contiguous note.",
            inputs=[Midi.Input("midi"), io.String.Input("phonemes", multiline=True, default="en_L-AA1 en_L-AA1 _")],
            outputs=[io.String.Output()],
        )

    @classmethod
    def execute(cls, midi, phonemes):
        return io.NodeOutput(json.dumps(from_midi(midi, phonemes), ensure_ascii=False))


class SoulXSing(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SoulXSing",
            display_name="Sing a Score (SoulX)",
            category="audio/vocals",
            description="Use an isolated reference with its aligned score. Supply target notes in score mode or both pitch contours in melody mode.",
            inputs=[
                Model.Input("model"),
                io.Audio.Input("reference"),
                io.String.Input("reference_score", multiline=True),
                io.String.Input("target_score", multiline=True),
                io.Combo.Input("control", options=["score", "melody"]),
                io.Int.Input("steps", default=32, min=1, max=100),
                io.Float.Input("guidance", default=3, min=0, max=10, step=0.1),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, model, reference, reference_score, target_score, control, steps, guidance, seed):
        wave = audio_ops.resample(reference["waveform"].cpu().float().mean(1), reference["sample_rate"], RATE)
        result = model.sing(wave, json.loads(reference_score), json.loads(target_score), control, steps, guidance, seed)
        return io.NodeOutput({"waveform": result, "sample_rate": RATE})


class ScoreExtension(ComfyExtension):
    async def get_node_list(self):
        return [SoulXScoreLoader, SoulXMidiScore, SoulXSing]


async def comfy_entrypoint():
    return ScoreExtension()
