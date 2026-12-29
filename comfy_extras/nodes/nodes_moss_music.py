from comfy.cmd import folder_paths
from comfy.ldm.audio.moss_music import MusicAssistant
from comfy_api.latest import ComfyExtension, io

Model = io.Custom("MOSS_MUSIC")


class MossMusicLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="MossMusicLoader",
            display_name="Load MOSS Music 8B Instruct",
            category="audio/analysis",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[f for f in files if "moss_music" in f.lower() and f.endswith(".safetensors")]
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(MusicAssistant(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class MossMusic(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MossMusic",
            display_name="Ask MOSS Music",
            category="audio/analysis",
            description="Ask about a recording or omit audio for text-only tasks. Treat transcriptions and musical labels as estimates.",
            inputs=[
                Model.Input("model"),
                io.String.Input(
                    "instruction", multiline=True, default="Describe the genre, instruments and vocals of this song."
                ),
                io.Int.Input("max_tokens", default=512, min=1, max=8192),
                io.Float.Input("temperature", default=0, min=0, max=2, step=0.05),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Audio.Input("audio", optional=True),
            ],
            outputs=[io.String.Output()],
        )

    @classmethod
    def execute(cls, model, instruction, max_tokens, temperature, seed, audio=None):
        return io.NodeOutput(model.answer(instruction, max_tokens, temperature, seed, audio))


class MusicExtension(ComfyExtension):
    async def get_node_list(self):
        return [MossMusicLoader, MossMusic]


async def comfy_entrypoint():
    return MusicExtension()
