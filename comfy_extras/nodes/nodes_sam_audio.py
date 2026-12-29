from comfy.cmd import folder_paths
from comfy.ldm.sam_audio.pipeline import SAMAudio
from comfy_api.latest import ComfyExtension, io

SAMModel = io.Custom("SAM_AUDIO")


class SAMAudioLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="SAMAudioLoader",
            display_name="Load SAM Audio",
            category="audio/stems",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[p for p in files if "sam-audio-" in p.lower() and p.endswith(".safetensors")]
                )
            ],
            outputs=[SAMModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        filename = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(SAMAudio.load(filename))


class SAMAudioExtract(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SAMAudioExtract",
            display_name="Extract Sound by Description (SAM Audio)",
            category="audio/stems",
            description="Describe the sound to keep. The first two outputs are mono estimates. The last subtracts the target from each original channel.",
            inputs=[
                SAMModel.Input("model"),
                io.Audio.Input("audio"),
                io.String.Input("description", default="a person singing", multiline=True),
                io.String.Input(
                    "time_hints",
                    default="",
                    multiline=True,
                    tooltip="One hint per line. + 1.5 3 marks a sound present from 1.5 to 3 seconds. - 4 6 marks its absence.",
                ),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input(
                    "steps", default=16, min=1, max=100, tooltip="Each midpoint step evaluates the network twice."
                ),
                io.Int.Input("window_seconds", default=20, min=2, max=60),
            ],
            outputs=[
                io.Audio.Output(display_name="target"),
                io.Audio.Output(display_name="predicted residual"),
                io.Audio.Output(display_name="mix minus target"),
            ],
        )

    @classmethod
    def execute(cls, model, audio, description, time_hints, seed, steps, window_seconds):
        wave, rate = audio["waveform"], audio["sample_rate"]
        target, residual = model.extract(wave, rate, description, time_hints, seed, steps, window_seconds)
        return io.NodeOutput(
            *({"waveform": part, "sample_rate": rate} for part in (target, residual, wave.float().cpu() - target))
        )


class SAMAudioExtension(ComfyExtension):
    async def get_node_list(self):
        return [SAMAudioLoader, SAMAudioExtract]


async def comfy_entrypoint():
    return SAMAudioExtension()
