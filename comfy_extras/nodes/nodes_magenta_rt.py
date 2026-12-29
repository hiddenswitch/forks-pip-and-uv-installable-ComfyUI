from comfy.cmd import folder_paths
from comfy.ldm.magenta_rt.model import ROLE_NAMES
from comfy.ldm.magenta_rt.pipeline import MagentaRT
from comfy_api.latest import ComfyExtension, io

Model = io.Custom("MAGENTA_RT")


def parse_style(text):
    if not text.strip():
        return []
    values = [int(token.strip()) for token in text.split(",")]
    if len(values) > 12 or any(not -1 <= value < 1024 for value in values):
        raise ValueError("Expected up to 12 MusicCoCa tokens from 0 to 1023 or -1 to mask a level")
    return values


class MagentaRTLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        models = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="MagentaRTLoader",
            display_name="Load Magenta RealTime 3",
            category="audio/accompaniment",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        name for name in models if "magenta_rt3" in name.lower() and name.endswith(".safetensors")
                    ],
                )
            ],
            outputs=[Model.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(MagentaRT(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class MagentaAccompany(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MagentaAccompany",
            display_name="Generate Accompaniment (Magenta RealTime 3)",
            category="audio/accompaniment",
            description="Render an isolated stereo performance alongside an existing recording. The source rate and length are preserved.",
            inputs=[
                Model.Input("model"),
                io.Audio.Input("audio"),
                io.Combo.Input("role", options=list(ROLE_NAMES)),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.String.Input(
                    "style_tokens",
                    default="",
                    tooltip="Optional comma-separated MusicCoCa levels from comfy.studio.magenta_style.",
                ),
                io.Float.Input("temperature", default=1.0, min=0, max=3, step=0.05),
                io.Int.Input("top_k", default=30, min=1, max=1024),
                io.Float.Input("audio_guidance", default=0.6, min=0, max=2, step=0.1),
                io.Float.Input("role_guidance", default=3.6, min=-1, max=4, step=0.2),
                io.Float.Input("style_guidance", default=1.4, min=-1, max=4, step=0.2),
            ],
            outputs=[io.Audio.Output(display_name="accompaniment")],
        )

    @classmethod
    def execute(
        cls, model, audio, role, seed, style_tokens, temperature, top_k, audio_guidance, role_guidance, style_guidance
    ):
        rate = audio["sample_rate"]
        wave = model.accompany(
            audio["waveform"],
            rate,
            role=role,
            seed=seed,
            style=parse_style(style_tokens),
            temperature=temperature,
            top_k=top_k,
            audio_guidance=audio_guidance,
            role_guidance=role_guidance,
            style_guidance=style_guidance,
        )
        return io.NodeOutput({"waveform": wave, "sample_rate": rate})


class MagentaExtension(ComfyExtension):
    async def get_node_list(self):
        return [MagentaRTLoader, MagentaAccompany]


async def comfy_entrypoint():
    return MagentaExtension()
