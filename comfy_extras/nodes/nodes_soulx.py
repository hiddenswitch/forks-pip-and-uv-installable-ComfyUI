from comfy.cmd import folder_paths
from comfy.ldm.soulx.pipeline import SoulX, prepare
from comfy_api.latest import ComfyExtension, io
from .nodes_vocal_pitch import PitchTrack

Voice = io.Custom("SOULX_REFERENCE")
Model = io.Custom("SOULX_SVC")


class SoulXLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="SoulXLoader",
            display_name="Load SoulX-Singer SVC",
            category="audio/vocals",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[f for f in files if "soulx_svc" in f.lower() and f.endswith(".safetensors")]
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(SoulX(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class SoulXReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SoulXReference",
            display_name="SoulX Singer Reference",
            category="audio/vocals",
            description="Use a clean, isolated, authorized vocal and its pitch track, up to 30 seconds.",
            inputs=[io.Audio.Input("audio"), PitchTrack.Input("pitch")],
            outputs=[Voice.Output()],
        )

    @classmethod
    def execute(cls, audio, pitch):
        if audio["waveform"].shape[-1] > 30 * audio["sample_rate"]:
            raise ValueError("Trim the singer reference to at most 30 seconds")
        return io.NodeOutput(prepare(audio, pitch))


class SoulXConvert(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SoulXConvert",
            display_name="Convert Singing Voice (SoulX)",
            category="audio/vocals",
            inputs=[
                Model.Input("model"),
                Voice.Input("reference"),
                io.Audio.Input("source"),
                PitchTrack.Input("pitch"),
                io.Int.Input("steps", default=32, min=1, max=100),
                io.Float.Input("guidance", default=3, min=0, max=10, step=0.1),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, model, reference, source, pitch, steps, guidance, seed):
        return io.NodeOutput(model.convert(reference, source, pitch, steps, guidance, seed))


class SoulXExtension(ComfyExtension):
    async def get_node_list(self):
        return [SoulXLoader, SoulXReference, SoulXConvert]


async def comfy_entrypoint():
    return SoulXExtension()
