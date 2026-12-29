"""Offline lyric editing and reusable, inspectable musical references."""

import json

from comfy_api.latest import ComfyExtension, io
from .nodes_moss_music import Model

Reference = io.Custom("MUSIC_REFERENCE")
CATEGORY = "audio/songwriting"


class MusicStyleReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicStyleReference",
            display_name="Describe a Music Reference",
            category=CATEGORY,
            description="Extract a reusable text description. Chain references to combine different aspects of several recordings.",
            inputs=[
                Model.Input("model"),
                io.Audio.Input("audio"),
                io.String.Input("focus", default="groove, tempo and instrumentation"),
                Reference.Input("previous", optional=True),
            ],
            outputs=[Reference.Output(), io.String.Output(display_name="style")],
        )

    @classmethod
    def execute(cls, model, audio, focus, previous=None):
        question = f"Describe only the {focus} of this recording in a brief comma-separated list of musical attributes. Omit artist names and lyrics."
        description = model.answer(question, 160, 0, 0, audio).strip()
        if not description:
            raise ValueError("The recording produced no style description")
        entries = (*(previous or ()), (focus, description))
        return io.NodeOutput(entries, "\n".join(f"{aspect}: {text}" for aspect, text in entries))


TASKS = {
    "write": "Write original song lyrics.",
    "revise": "Revise the supplied lyrics. Keep the melody singable by preserving stresses and syllable counts.",
    "translate": "Translate the supplied lyrics for singing. Preserve meaning, section order and approximate syllable counts.",
    "arrange": "Plan a song with named sections, bar counts, instrumentation, dynamics and transitions.",
    "style": "Return one concise music generation prompt covering tempo, genre, vocal character, arrangement and instruments. Omit lyrics.",
}


class SongwritingAssistant(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SongwritingAssistant",
            display_name="Write, Revise or Translate a Song",
            category=CATEGORY,
            inputs=[
                Model.Input("model"),
                io.Combo.Input("task", options=list(TASKS)),
                io.String.Input("language", default="English"),
                io.String.Input("brief", multiline=True, default="A verse and chorus about an overnight train."),
                io.String.Input("lyrics", multiline=True, default=""),
                io.Int.Input("max_tokens", default=512, min=1, max=8192),
                io.Float.Input("temperature", default=0.7, min=0, max=2, step=0.01),
                io.Int.Input("seed", default=42, min=0, max=2**64 - 1, control_after_generate=True),
                Reference.Input("references", optional=True),
            ],
            outputs=[io.String.Output(display_name="result"), io.String.Output(display_name="references_json")],
        )

    @classmethod
    def execute(cls, model, task, language, brief, lyrics, max_tokens, temperature, seed, references=None):
        if task in ("translate", "revise") and not lyrics.strip():
            raise ValueError("Supply the lyrics to edit")
        style = json.dumps(references or [], ensure_ascii=False)
        instruction = (
            f"{TASKS[task]} Use {language}. Brief: {brief}\nStyle references: {style}\nSource lyrics: {lyrics}"
        )
        if task == "translate":
            instruction = (
                f"Style references: {style}\n{brief}\n{lyrics}\n"
                f"Translate the above lyrics into {language}. Output ONLY the {language} translation, line by line. Keep section headers."
            )
        elif task in ("write", "revise"):
            instruction += "\nUse English section tags in square brackets. Return only lyrics and tags."
        return io.NodeOutput(model.answer(instruction, max_tokens, temperature, seed), style)


class SongwritingExtension(ComfyExtension):
    async def get_node_list(self):
        return [MusicStyleReference, SongwritingAssistant]


async def comfy_entrypoint():
    return SongwritingExtension()
