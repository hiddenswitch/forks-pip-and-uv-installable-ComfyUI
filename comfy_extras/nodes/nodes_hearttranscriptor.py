import json

from comfy.audio_encoders.hearttranscriptor import HeartTranscriptor, lrc_line
from comfy.cmd import folder_paths
from comfy_api.latest import ComfyExtension, io

Transcriptor = io.Custom("HEARTTRANSCRIPTOR")
TimedLyrics = io.Custom("TIMED_LYRICS")


class HeartTranscriptorLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="HeartTranscriptorLoader",
            display_name="Load HeartTranscriptor",
            category="audio/lyrics",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        name for name in names if "hearttranscriptor" in name.lower() and name.endswith(".safetensors")
                    ],
                )
            ],
            outputs=[Transcriptor.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(HeartTranscriptor(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class TranscribeLyrics(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TranscribeLyrics",
            display_name="Transcribe Lyrics (HeartTranscriptor)",
            category="audio/lyrics",
            description="Recognize 30-second windows. JSON includes estimated word timing. LRC may have only one line per window.",
            inputs=[
                Transcriptor.Input("model"),
                io.Audio.Input("audio"),
                io.String.Input(
                    "language",
                    default="auto",
                    tooltip="Whisper language code such as en, ja or zh. Auto detects from the first non-silent window.",
                ),
            ],
            outputs=[
                TimedLyrics.Output(),
                io.String.Output(display_name="lyrics"),
                io.String.Output(display_name="LRC"),
                io.String.Output(display_name="JSON"),
            ],
        )

    @classmethod
    def execute(cls, model, audio, language):
        result = model.transcribe(audio["waveform"], audio["sample_rate"], language.strip().lower())
        lines = result["segments"]
        text = "\n".join(s["text"] for s in lines)
        lrc = "\n".join(lrc_line(s, result["sample_rate"]) for s in lines)
        return io.NodeOutput(result, text, lrc, json.dumps(result, ensure_ascii=False))


class LyricsExtension(ComfyExtension):
    async def get_node_list(self):
        return [HeartTranscriptorLoader, TranscribeLyrics]


async def comfy_entrypoint():
    return LyricsExtension()
