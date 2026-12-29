import json

from comfy.cmd import folder_paths
from comfy.ldm.rosvot.pipeline import Transcriber
from comfy_api.latest import ComfyExtension, io
from .nodes_midi import Midi

Model = io.Custom("ROSVOT")


class RosvotLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="RosvotLoader",
            display_name="Load ROSVOT and RWBD",
            category="audio/vocals",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[name for name in files if "rosvot" in name.lower() and name.endswith(".safetensors")],
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(Transcriber(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class SingingToMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SingingToMidi",
            display_name="Transcribe Singing (ROSVOT)",
            category="audio/vocals",
            description="Extract a monophonic vocal melody and estimated word boundaries from isolated singing.",
            inputs=[
                Model.Input("model"),
                io.Audio.Input("audio"),
                io.Float.Input("bpm", default=120, min=10, max=600),
                io.Float.Input("threshold", default=0.85, min=0, max=1, step=0.01),
            ],
            outputs=[
                Midi.Output(),
                io.String.Output(display_name="score JSON"),
                io.String.Output(display_name="word boundaries JSON"),
            ],
        )

    @classmethod
    def execute(cls, model, audio, bpm, threshold):
        score, words = model.transcribe(audio["waveform"], audio["sample_rate"], bpm, threshold)
        boundaries = dict(sample_rate=score["sample_rate"], samples=score["samples"], boundaries=words)
        return io.NodeOutput(score, json.dumps(score), json.dumps(boundaries))


class RosvotExtension(ComfyExtension):
    async def get_node_list(self):
        return [RosvotLoader, SingingToMidi]


async def comfy_entrypoint():
    return RosvotExtension()
