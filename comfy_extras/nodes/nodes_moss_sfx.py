from comfy.cmd import folder_paths
from comfy.ldm.audio.moss_sfx import RATE, SoundEffect
from comfy_api.latest import ComfyExtension, io

Model = io.Custom("MOSS_SOUND_EFFECT")


class MossSoundEffectLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="MossSoundEffectLoader",
            display_name="Load MOSS SoundEffect v2",
            category="audio/sound effects",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[f for f in files if "moss_sfx" in f.lower() and f.endswith(".safetensors")]
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(SoundEffect(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class MossSoundEffect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MossSoundEffect",
            display_name="Generate Sound Effect (MOSS v2)",
            category="audio/sound effects",
            description="Synthesize a mono sound effect at 48 kHz. Duration conditions the text and trims the full 30-second render.",
            inputs=[
                Model.Input("model"),
                io.String.Input("prompt", multiline=True, default="A heavy wooden door slams shut in a quiet hallway."),
                io.String.Input("negative", multiline=True, default=""),
                io.Float.Input("seconds", default=5, min=0.1, max=30, step=0.1),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=100, min=1, max=500),
                io.Float.Input("guidance", default=4, min=0, max=20, step=0.1),
                io.Float.Input("shift", default=5, min=0.1, max=20, step=0.1),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, model, prompt, negative, seconds, seed, steps, guidance, shift):
        wave = model.generate(prompt, negative, seconds, seed, steps, guidance, shift)
        return io.NodeOutput({"waveform": wave, "sample_rate": RATE})


class SoundEffectExtension(ComfyExtension):
    async def get_node_list(self):
        return [MossSoundEffectLoader, MossSoundEffect]


async def comfy_entrypoint():
    return SoundEffectExtension()
