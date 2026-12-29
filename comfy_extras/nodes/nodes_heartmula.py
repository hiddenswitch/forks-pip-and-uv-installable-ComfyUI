from comfy.cmd import folder_paths
from comfy.ldm.heartmula.codec import RATE, HeartCodec
from comfy.ldm.heartmula.cover import MuLaCover, lead_sheet
from comfy.ldm.heartmula.generator import HeartMuLa
from comfy_api.latest import ComfyExtension, io
from .nodes_midi import Midi

HeartModel = io.Custom("HEARTMULA")
CodecModel = io.Custom("HEARTCODEC")
Codes = io.Custom("HEART_AUDIO_CODES")


def choices(prefix):
    names = folder_paths.get_filename_list("audio_encoders")
    return io.Combo.Input(
        "model_name", options=[n for n in names if prefix in n.lower() and n.endswith(".safetensors")]
    )


class HeartMuLaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HeartMuLaLoader",
            display_name="Load HeartMuLa 3B",
            category="audio/HeartMuLa",
            inputs=[choices("heartmula")],
            outputs=[HeartModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(HeartMuLa(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class HeartCodecLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HeartCodecLoader",
            display_name="Load HeartCodec",
            category="audio/HeartMuLa",
            inputs=[choices("heartcodec")],
            outputs=[CodecModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(HeartCodec(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


def generation_inputs(top_k):
    return [
        io.String.Input("tags", default="jazz,pop,piano", multiline=True),
        io.String.Input("lyrics", default="[Verse]\n", multiline=True),
        io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
        io.Float.Input("max_seconds", default=120, min=1, max=480, step=0.08),
        io.Float.Input("guidance", default=1.5, min=1, max=10, step=0.05),
        io.Int.Input("top_k", default=top_k, min=1, max=8197),
        io.Float.Input("temperature", default=1, min=0.01, max=3, step=0.01),
    ]


class HeartMuLaGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HeartMuLaGenerate",
            display_name="Generate Song (HeartMuLa)",
            category="audio/HeartMuLa",
            inputs=[
                HeartModel.Input("model"),
                *generation_inputs(50),
            ],
            outputs=[Codes.Output(), io.Float.Output(display_name="duration")],
        )

    @classmethod
    def execute(cls, model, tags, lyrics, seed, max_seconds, guidance, top_k, temperature):
        codes = model.generate(tags, lyrics, seed, max_seconds, guidance, top_k, temperature)
        return io.NodeOutput(codes, codes.size(1) * 0.08)


class HeartCodecDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HeartCodecDecode",
            display_name="Decode Song (HeartCodec)",
            category="audio/HeartMuLa",
            inputs=[
                CodecModel.Input("codec"),
                Codes.Input("codes"),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF),
                io.Int.Input("steps", default=10, min=1, max=100),
                io.Float.Input("guidance", default=1.25, min=1, max=10, step=0.05),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, codec, codes, seed, steps, guidance):
        wave = codec.decode(codes, seed, steps, guidance)
        return io.NodeOutput(dict(waveform=wave[None], sample_rate=RATE))


CoverModel = io.Custom("MULACOVER")


class MuLaCoverLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuLaCoverLoader",
            display_name="Load MuLaCover",
            category="audio/HeartMuLa",
            inputs=[choices("mulacover")],
            outputs=[CoverModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(MuLaCover(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class MuLaCoverGenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuLaCoverGenerate",
            display_name="Cover a MIDI Score (MuLaCover)",
            category="audio/HeartMuLa",
            description="Select the source program for each musical part. Use -1 to omit a part. The guide is quantized to sixteenth notes.",
            inputs=[
                CoverModel.Input("model"),
                Midi.Input("midi"),
                io.Int.Input("melody", min=-1, max=129, default=0),
                io.Int.Input("chords", min=-1, max=129, default=-1),
                io.Int.Input("drums", min=-1, max=129, default=128),
                *generation_inputs(250),
            ],
            outputs=[Codes.Output(), io.Float.Output(display_name="duration")],
        )

    @classmethod
    def execute(cls, model, midi, melody, chords, drums, tags, lyrics, seed, max_seconds, guidance, top_k, temperature):
        parts = [p for p in (melody, chords, drums) if p >= 0]
        if len(parts) != len(set(parts)):
            raise ValueError("Use distinct MIDI programs or -1 to omit a part")
        sheet = lead_sheet(midi, melody, drums, chords)
        codes = model.generate(sheet, tags, lyrics, seed, max_seconds, guidance, top_k, temperature)
        return io.NodeOutput(codes, codes.size(1) * 0.08)


class HeartExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            HeartMuLaLoader,
            HeartCodecLoader,
            HeartMuLaGenerate,
            HeartCodecDecode,
            MuLaCoverLoader,
            MuLaCoverGenerate,
        ]


async def comfy_entrypoint():
    return HeartExtension()
