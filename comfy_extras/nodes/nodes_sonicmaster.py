from comfy.cmd import folder_paths
from comfy.ldm.audio.sonicmaster import SonicMaster
from comfy_api.latest import ComfyExtension, io

Model = io.Custom("SONICMASTER")


class SonicMasterLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="SonicMasterLoader",
            display_name="Load SonicMaster",
            category="audio/mastering",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[f for f in files if "sonicmaster" in f.lower() and f.endswith(".safetensors")],
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(SonicMaster(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class SonicMasterAudio(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SonicMasterAudio",
            display_name="Master with SonicMaster",
            category="audio/mastering",
            description="Process a recording at 44.1 kHz stereo with overlap and audio conditioning. Mix zero passes the original through.",
            inputs=[
                Model.Input("model"),
                io.Audio.Input("audio"),
                io.String.Input(
                    "instruction",
                    multiline=True,
                    default="Increase the clarity of this song by emphasizing treble frequencies.",
                ),
                io.Int.Input("steps", default=10, min=1, max=100),
                io.Float.Input("guidance", default=1, min=1, max=10, step=0.1),
                io.Float.Input("mix", default=1, min=0, max=1, step=0.01),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, model, audio, instruction, steps, guidance, mix):
        return io.NodeOutput(model.master(audio, instruction, steps, guidance, mix))


class SonicMasterExtension(ComfyExtension):
    async def get_node_list(self):
        return [SonicMasterLoader, SonicMasterAudio]


async def comfy_entrypoint():
    return SonicMasterExtension()
