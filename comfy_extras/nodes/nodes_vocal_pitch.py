import json
import torch

from comfy.cmd import folder_paths
from comfy.ldm.audio.rmvpe import RMVPE
from comfy_api.latest import ComfyExtension, io
from .nodes_midi import Midi

PitchTrack = io.Custom("PITCH_TRACK")
PitchModel = io.Custom("RMVPE")


class RMVPELoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        names = folder_paths.get_filename_list("audio_encoders")
        return io.Schema(
            node_id="RMVPELoader",
            display_name="Load RMVPE",
            category="audio/vocals",
            inputs=[
                io.Combo.Input(
                    "model_name", options=[n for n in names if "rmvpe" in n.lower() and n.endswith(".safetensors")]
                )
            ],
            outputs=[PitchModel.Output()],
        )

    @classmethod
    def execute(cls, model_name):
        return io.NodeOutput(RMVPE(folder_paths.get_full_path_or_raise("audio_encoders", model_name)))


class VocalPitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VocalPitch",
            display_name="Extract Vocal Pitch (RMVPE)",
            category="audio/vocals",
            inputs=[
                PitchModel.Input("model"),
                io.Audio.Input("audio"),
                io.Float.Input("threshold", default=0.03, min=0, max=1, step=0.005),
            ],
            outputs=[PitchTrack.Output()],
        )

    @classmethod
    def execute(cls, model, audio, threshold):
        return io.NodeOutput(model.track(audio["waveform"], audio["sample_rate"], threshold))


def tune(track, semitones, strength, midi=None):
    hz = track["hz"]
    if not semitones and not strength:
        return track
    notes = 69 + 12 * torch.log2(hz.clamp_min(1) / 440)
    target = notes.round()
    if midi is not None:
        target = notes.clone()
        positions = track["positions"]
        last = 0
        for note in sorted(midi["notes"], key=lambda n: n["start"]):
            if note.get("program", midi["program"]) == 128:
                continue
            if note["start"] < last:
                raise ValueError("Use a monophonic MIDI guide for vocal pitch")
            last = note["end"]
            bounds = torch.tensor(
                [round(note[k] * track["sample_rate"] / midi["sample_rate"]) for k in ("start", "end")]
            )
            start, end = torch.searchsorted(positions, bounds).tolist()
            target[start:end] = note["pitch"]
    tuned = 440 * torch.exp2((torch.lerp(notes, target, float(strength)) + semitones - 69) / 12)
    return {**track, "hz": torch.where(track["voiced"], tuned, hz)}


class TuneVocalPitch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TuneVocalPitch",
            display_name="Tune or Transpose Vocal Pitch",
            category="audio/vocals",
            description="Adjust a pitch guide for synthesis. Target the nearest semitone or monophonic MIDI notes, then transpose. Gaps in a MIDI guide retain the original contour.",
            inputs=[
                PitchTrack.Input("pitch"),
                io.Float.Input("semitones", default=0, min=-24, max=24, step=0.01),
                io.Float.Input("strength", default=0, min=0, max=1, step=0.01),
                Midi.Input("midi", optional=True),
            ],
            outputs=[PitchTrack.Output()],
        )

    @classmethod
    def execute(cls, pitch, semitones, strength, midi=None):
        return io.NodeOutput(tune(pitch, semitones, strength, midi))


class PitchToJson(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PitchToJson",
            display_name="Pitch Track to JSON",
            category="audio/vocals",
            inputs=[PitchTrack.Input("pitch")],
            outputs=[io.String.Output()],
        )

    @classmethod
    def execute(cls, pitch):
        return io.NodeOutput(
            json.dumps({key: v.tolist() if torch.is_tensor(v) else v for key, v in pitch.items()}, allow_nan=False)
        )


class PitchExtension(ComfyExtension):
    async def get_node_list(self):
        return [RMVPELoader, VocalPitch, TuneVocalPitch, PitchToJson]


async def comfy_entrypoint():
    return PitchExtension()
