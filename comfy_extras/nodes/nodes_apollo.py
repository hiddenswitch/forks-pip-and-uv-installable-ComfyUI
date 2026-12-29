import torch

from comfy import model_management, utils
from comfy.cmd import folder_paths
from comfy.ldm.audio.apollo import FFT, Apollo
from comfy.ldm.audio_separation import RATE, WindowedSeparator
from comfy_api.latest import ComfyExtension, io

Restorer = io.Custom("APOLLO_RESTORER")


class ApolloLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ApolloLoader",
            display_name="Load Apollo",
            category="audio/restoration",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        p
                        for p in folder_paths.get_filename_list("audio_encoders")
                        if p.endswith(".safetensors") and "apollo" in p.lower()
                    ],
                )
            ],
            outputs=[Restorer.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        path = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        weights, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (metadata or {}).get("apollo") != "v1":
            raise ValueError("Expected converted Apollo weights")
        with torch.device("meta"):
            model = Apollo()
        model.load_state_dict(weights, strict=True, assign=True)
        return io.NodeOutput(WindowedSeparator(model, model_management.get_torch_device()))


class ApolloRestore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ApolloRestore",
            display_name="Restore Compressed Music (Apollo)",
            category="audio/restoration",
            inputs=[
                Restorer.Input("model"),
                io.Audio.Input("audio"),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Blend with the original. Full restoration can change transients and levels.",
                ),
                io.Int.Input("window_seconds", default=8, min=2, max=30, tooltip="Reduce for lower memory use."),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    @torch.inference_mode()
    def execute(cls, model, audio, strength, window_seconds):
        wave, rate = audio["waveform"], audio["sample_rate"]
        if wave.ndim != 3 or not wave.size(0) or wave.size(1) not in (1, 2) or not wave.size(-1) or rate <= 0:
            raise ValueError("Apollo expects nonempty mono or stereo audio and a positive sample rate")
        if not 0 <= strength <= 1 or not 2 <= window_seconds <= 30:
            raise ValueError("Invalid Apollo strength or window duration")
        if strength == 0:
            return io.NodeOutput(audio)
        samples = (wave.size(-1) * RATE + rate - 1) // rate
        segment = min(window_seconds * RATE, max(FFT, samples))
        tracks = []
        for item in wave:
            restored = model.render(item, rate, segment, 1)[0, : item.size(0)]
            tracks.append(torch.lerp(item.float().cpu(), restored, strength))
        return io.NodeOutput({"waveform": torch.stack(tracks), "sample_rate": rate})


class ApolloExtension(ComfyExtension):
    async def get_node_list(self):
        return [ApolloLoader, ApolloRestore]


async def comfy_entrypoint():
    return ApolloExtension()
