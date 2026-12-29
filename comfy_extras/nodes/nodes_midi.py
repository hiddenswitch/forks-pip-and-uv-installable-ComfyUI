import json
from pathlib import Path

from comfy import audio as audio_ops
from comfy.cmd import folder_paths
from comfy.ldm.audio.basic_pitch import RATE, Transcriber, decode
from comfy.ldm.audio import muscriptor
from comfy.midi import encode_midi
from comfy_api.latest import ComfyExtension, io, ui
from .nodes_stem_fission import AudioStems

Midi = io.Custom("MIDI")
PitchModel = io.Custom("BASIC_PITCH")


class BasicPitchLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="BasicPitchLoader",
            display_name="Load Basic Pitch",
            category="audio/MIDI",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[n for n in names if "basic_pitch" in n.lower() and n.endswith(".safetensors")],
                )
            ],
            outputs=[PitchModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(Transcriber(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


def settings():
    return [
        io.Float.Input("bpm", default=120, min=10, max=600, tooltip="Sets the MIDI tempo without changing note times."),
        io.Float.Input("onset_threshold", default=0.5, min=0.01, max=1, step=0.01),
        io.Float.Input("frame_threshold", default=0.3, min=0.01, max=1, step=0.01),
        io.Float.Input("minimum_ms", default=127.7, min=0, max=10000, step=0.1),
    ]


def transcribe(model, wave, rate, program, bpm, onset_threshold, frame_threshold, minimum_ms):
    if wave.ndim != 3 or wave.size(0) != 1 or not wave.size(1) or not wave.size(-1) or rate <= 0:
        raise ValueError("Basic Pitch expects one nonempty recording")
    mono = audio_ops.resample(wave[0].float().cpu().mean(0), rate, RATE)
    notes = decode(model.predict(mono), rate, onset_threshold, frame_threshold, minimum_ms)
    return dict(sample_rate=rate, samples=wave.size(-1), program=program, bpm=bpm, notes=notes)


class BasicPitchTranscribe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="BasicPitchTranscribe",
            display_name="Audio to MIDI (Basic Pitch)",
            category="audio/MIDI",
            inputs=[
                PitchModel.Input("model"),
                io.Audio.Input("audio"),
                io.Int.Input("program", default=0, min=0, max=127),
                *settings(),
            ],
            outputs=[Midi.Output(), io.String.Output(display_name="score JSON")],
        )

    @classmethod
    def execute(cls, model, audio, program, bpm, onset_threshold, frame_threshold, minimum_ms):
        score = transcribe(
            model, audio["waveform"], audio["sample_rate"], program, bpm, onset_threshold, frame_threshold, minimum_ms
        )
        return io.NodeOutput(score, json.dumps(score))


def save_score(score, filename_prefix, pitch_bends):
    data = encode_midi(score, pitch_bends)
    directory, base, index, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory()
    )
    name = f"{base}_{index:05}.mid"
    with (Path(directory) / name).open("xb") as stream:
        stream.write(data)
    return (Path(subfolder) / name).as_posix()


class SaveMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveMidi",
            display_name="Save MIDI",
            category="audio/MIDI",
            inputs=[
                Midi.Input("midi"),
                io.String.Input("filename_prefix", default="midi/notes"),
                io.Boolean.Input("pitch_bends", default=True),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, midi, filename_prefix, pitch_bends):
        return io.NodeOutput(ui=ui.PreviewText(save_score(midi, filename_prefix, pitch_bends)))


class SaveStemMidi(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveStemMidi",
            display_name="Transcribe Stems to MIDI (Basic Pitch)",
            category="audio/MIDI",
            description="One file per stem. Tuned instruments work best. Drum and effect tracks are pitch estimates, not drum maps.",
            inputs=[
                PitchModel.Input("model"),
                AudioStems.Input("stems"),
                io.String.Input("filename_prefix", default="midi/stems"),
                io.Boolean.Input("pitch_bends", default=True),
                *settings(),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, model, stems, filename_prefix, pitch_bends, bpm, onset_threshold, frame_threshold, minimum_ms):
        _, rate, tracks = stems
        programs = {
            "bass": 33,
            "vocals": 53,
            "ac_guitar": 25,
            "e_guitar": 27,
            "wind": 73,
            "pitched_perc": 11,
            "keys": 4,
            "sitar": 104,
            "strings": 48,
            "guitar": 25,
        }
        paths = []
        for name, wave in tracks.items():
            score = transcribe(
                model, wave, rate, programs.get(name, 0), bpm, onset_threshold, frame_threshold, minimum_ms
            )
            paths.append(save_score(score, f"{filename_prefix}_{name}", pitch_bends))
        return io.NodeOutput(ui=ui.PreviewText("\n".join(paths)))


MuModel = io.Custom("MUSCRIPTOR")


class MuScriptorLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="MuScriptorLoader",
            display_name="Load MuScriptor Large",
            category="audio/MIDI",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[n for n in names if "muscriptor" in n.lower() and n.endswith(".safetensors")]
                )
            ],
            outputs=[MuModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(muscriptor.MuScriptor(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class MuScriptorTranscribe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MuScriptorTranscribe",
            display_name="Mix to Multitrack MIDI (MuScriptor)",
            category="audio/MIDI",
            description="Greedy decoding with notes tied across five-second windows. Velocity is fixed. Use Save MIDI to export one track per program.",
            inputs=[
                MuModel.Input("model"),
                io.Audio.Input("audio"),
                io.Float.Input("bpm", default=120, min=10, max=600),
            ],
            outputs=[Midi.Output(), io.String.Output(display_name="score JSON")],
        )

    @classmethod
    def execute(cls, model, audio, bpm):
        wave, rate = audio["waveform"], audio["sample_rate"]
        if wave.ndim != 3 or wave.size(0) != 1 or not wave.size(1) or not wave.size(-1) or rate <= 0:
            raise ValueError("MuScriptor expects one nonempty recording")
        mono = audio_ops.resample(wave[0].float().cpu().mean(0), rate, muscriptor.RATE)
        score = model.transcribe(mono, rate, wave.size(-1), bpm)
        return io.NodeOutput(score, json.dumps(score))


class MidiFromJson(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MidiFromJson",
            display_name="Edit MIDI Score (JSON)",
            category="audio/MIDI",
            inputs=[
                io.String.Input(
                    "score",
                    multiline=True,
                    default='{"sample_rate":48000,"samples":48000,"program":0,"bpm":120,"notes":[]}',
                )
            ],
            outputs=[Midi.Output()],
        )

    @classmethod
    def execute(cls, score):
        data = json.loads(score)
        if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
            raise ValueError("Supply a JSON score with a notes list")

        def integer(item, key, low, high):
            value = item.get(key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Expected {key} in [{low}, {high}]")
            return value

        integer(data, "sample_rate", 1, 768000)
        samples = integer(data, "samples", 1, 2**53)
        integer(data, "program", 0, 127)
        if type(data.get("bpm")) not in (float, int) or not 10 <= data["bpm"] <= 600:
            raise ValueError("Expected a tempo of 10 to 600 BPM")
        for event in data["notes"]:
            if not isinstance(event, dict):
                raise ValueError("Expected a note object")
            start = integer(event, "start", 0, samples - 1)
            end = integer(event, "end", start + 1, samples)
            integer(event, "pitch", 0, 127)
            integer(event, "velocity", 1, 127)
            if "program" in event:
                integer(event, "program", 0, 129)
            if not isinstance(event.get("bends", []), list):
                raise ValueError("Expected a list of bend points")
            for bend in event.get("bends", []):
                if (
                    not isinstance(bend, list)
                    or len(bend) != 2
                    or type(bend[0]) is not int
                    or not start <= bend[0] < end
                    or type(bend[1]) not in (int, float)
                    or not -900 <= bend[1] <= 900
                ):
                    raise ValueError("Expected bend points as [sample, cents] within the note")
        return io.NodeOutput(data)


class MidiExtension(ComfyExtension):
    async def get_node_list(self):
        return [
            BasicPitchLoader,
            BasicPitchTranscribe,
            SaveMidi,
            SaveStemMidi,
            MidiFromJson,
            MuScriptorLoader,
            MuScriptorTranscribe,
        ]


async def comfy_entrypoint():
    return MidiExtension()
