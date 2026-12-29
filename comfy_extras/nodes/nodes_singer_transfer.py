from comfy.cmd import folder_paths
from comfy.ldm.singer_transfer.pipeline import Transfer, prepare
from comfy_api.latest import ComfyExtension, io
from .nodes_vocal_pitch import PitchTrack

Model = io.Custom("SINGER_TRANSFER")
Voice = io.Custom("SINGER_TIMBRE")


class SingerTransferLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="SingerTransferLoader",
            display_name="Load Seed-VC or YingMusic-SVC",
            category="audio/vocals",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[f for f in names if f.lower().endswith(("seed_vc.safetensors", "yingmusic.safetensors"))],
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(Transfer(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class SingerTimbre(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SingerTimbre",
            display_name="Encode Singer Timbre",
            category="audio/vocals",
            description="Encode an authorized isolated vocal and matching pitch track. Reuse this reference with the same model.",
            inputs=[Model.Input("model"), io.Audio.Input("audio"), PitchTrack.Input("pitch")],
            outputs=[Voice.Output()],
        )

    @classmethod
    def execute(cls, model, audio, pitch):
        return io.NodeOutput(model.reference(*prepare(audio, pitch)))


class SingerTransfer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SingerTransfer",
            display_name="Transfer Singer Timbre",
            category="audio/vocals",
            description="Render a mono 44.1 kHz vocal. Use Tune Vocal Pitch upstream to change register or correct notes.",
            inputs=[
                Model.Input("model"),
                Voice.Input("reference"),
                io.Audio.Input("audio"),
                PitchTrack.Input("pitch"),
                io.Int.Input("steps", default=30, min=1, max=150),
                io.Float.Input("guidance", default=0.7, min=0, max=5, step=0.05),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, model, reference, audio, pitch, steps, guidance, seed):
        return io.NodeOutput(model.convert(reference, *prepare(audio, pitch), steps, guidance, seed))


class TransferExtension(ComfyExtension):
    async def get_node_list(self):
        return [SingerTransferLoader, SingerTimbre, SingerTransfer]


async def comfy_entrypoint():
    return TransferExtension()
