import hashlib
import json
from pathlib import Path

from comfy.cmd import folder_paths
from comfy.score_render import import_score, render
from comfy_api.latest import ComfyExtension, io
from .nodes_midi import Midi


def score_path(name):
    if Path(name).name != name or Path(name).suffix.lower() not in {".mid", ".midi"}:
        raise ValueError("Select a MIDI file from input")
    return Path(folder_paths.get_input_directory()) / name


class LoadMusicMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        root = Path(folder_paths.get_input_directory())
        return io.Schema(
            node_id="LoadMusicMidi",
            display_name="Load Standard MIDI File",
            category="audio/MIDI",
            inputs=[
                io.Combo.Input(
                    "filename",
                    options=sorted(
                        f.name for f in root.glob("*") if f.is_file() and f.suffix.lower() in {".mid", ".midi"}
                    ),
                )
            ],
            outputs=[Midi.Output(), io.String.Output(display_name="editable_notes_json")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename):
        return hashlib.sha256(score_path(filename).read_bytes()).hexdigest()

    @classmethod
    def execute(cls, filename):
        score = import_score(score_path(filename).read_bytes(), 48000)
        notes = {k: score[k] for k in ("notes", "samples", "sample_rate", "bpm", "program")}
        return io.NodeOutput(score, json.dumps(notes))


class RenderMusicMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RenderMusicMidi",
            display_name="Render MIDI with SoundFont",
            category="audio/MIDI",
            description="Install FluidSynth 2 and mido. Stage trusted SF2 or SF3 instruments in models/soundfonts. Imported files retain original performance controls.",
            inputs=[
                Midi.Input("midi"),
                io.Combo.Input("soundfont", options=folder_paths.get_filename_list("soundfonts")),
                io.Int.Input("sample_rate", default=48000, min=22050, max=96000),
                io.Float.Input("gain", default=0.35, min=0, max=10, step=0.01),
                io.Float.Input("tail_seconds", default=2, min=0, max=30),
                io.Boolean.Input("pitch_bends", default=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, midi, soundfont, sample_rate, gain, tail_seconds, pitch_bends):
        path = folder_paths.get_full_path_or_raise("soundfonts", soundfont)
        return io.NodeOutput(render(midi, path, sample_rate, gain, tail_seconds, pitch_bends))


class ScoreExtension(ComfyExtension):
    async def get_node_list(self):
        return [LoadMusicMidi, RenderMusicMidi]


async def comfy_entrypoint():
    return ScoreExtension()
