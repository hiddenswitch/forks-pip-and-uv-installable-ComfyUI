import torch

from comfy.cmd import folder_paths
from comfy.ldm.stem_fission.pipeline import MODELS, QUALITY, StemSeparator
from comfy_api.latest import ComfyExtension, io, ui

SeparatorModel = io.Custom("STEM_FISSION")
AudioStems = io.Custom("AUDIO_STEMS")
STEMS = list(dict.fromkeys(name for model in MODELS.values() for name in model.stems))


class StemFissionLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="StemFissionLoader",
            display_name="Load Stem Fission",
            category="audio/stems",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[p for p in folder_paths.get_filename_list("audio_encoders") if p.endswith(".safetensors")],
                ),
                io.Combo.Input(
                    "target",
                    options=["all", *STEMS],
                    tooltip="Large can skip unused separation heads. Dereverb supports vocals and reverb.",
                ),
                io.Combo.Input(
                    "quality",
                    options=["default", *QUALITY],
                    tooltip="Default uses medium for Small and highest for Large.",
                ),
            ],
            outputs=[SeparatorModel.Output()],
        )

    @classmethod
    def execute(cls, model_name, target, quality):
        path = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(StemSeparator.load(path, target, quality))


class StemFissionSeparate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="StemFissionSeparate",
            display_name="Separate Audio (Stem Fission)",
            search_aliases=["isolate vocals", "dereverb", "source separation"],
            category="audio/stems",
            inputs=[SeparatorModel.Input("model"), io.Audio.Input("audio")],
            outputs=[AudioStems.Output()],
        )

    @classmethod
    def execute(cls, model, audio):
        waveform, rate = audio["waveform"], audio["sample_rate"]
        if waveform.ndim != 3 or not waveform.shape[0] or rate <= 0:
            raise ValueError("Expected a nonempty audio batch and a positive sample rate")
        tracks = {name: [] for name in model.stems}
        for item in waveform:
            for name, estimate in model.separate(item, rate).items():
                tracks[name].append(estimate)
        return io.NodeOutput((waveform.cpu().float(), rate, {k: torch.stack(v) for k, v in tracks.items()}))


class SelectAudioStem(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SelectAudioStem",
            display_name="Select Audio Stem",
            category="audio/stems",
            search_aliases=["karaoke", "instrumental", "acapella"],
            inputs=[AudioStems.Input("stems"), io.Combo.Input("stem", options=STEMS)],
            outputs=[io.Audio.Output(display_name="isolated"), io.Audio.Output(display_name="mix minus stem")],
        )

    @classmethod
    def execute(cls, stems, stem):
        mix, rate, tracks = stems
        if stem not in tracks:
            raise ValueError(f"Requested {stem}. Available stems: {', '.join(tracks)}")
        selected = tracks[stem]
        return io.NodeOutput(
            {"waveform": selected, "sample_rate": rate}, {"waveform": mix - selected, "sample_rate": rate}
        )


class RemixAudioStem(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RemixAudioStem",
            display_name="Remix Audio Stem",
            category="audio/stems",
            description="Adjust one stem or replace it with aligned audio. Times are measured from the start of the mix. A zero end extends to the end.",
            inputs=[
                AudioStems.Input("stems"),
                io.Combo.Input("stem", options=STEMS),
                io.Float.Input("gain_db", default=0.0, min=-96.0, max=24.0, step=0.1, tooltip="-96 mutes the stem."),
                io.Float.Input("start_seconds", default=0.0, min=0.0, max=86400.0),
                io.Float.Input("end_seconds", default=0.0, min=0.0, max=86400.0),
                io.Float.Input("fade_ms", default=20.0, min=0.0, max=5000.0),
                io.Audio.Input(
                    "replacement",
                    optional=True,
                    tooltip="Full-length aligned mono or stereo track at the mix sample rate.",
                ),
            ],
            outputs=[io.Audio.Output(), AudioStems.Output()],
        )

    @classmethod
    def execute(cls, stems, stem, gain_db, start_seconds, end_seconds, fade_ms, replacement=None):
        mix, rate, tracks = stems
        if stem not in tracks:
            raise ValueError(f"Requested {stem}. Available stems: {', '.join(tracks)}")
        old = tracks[stem]
        start = round(start_seconds * rate)
        end = round(end_seconds * rate) if end_seconds else old.shape[-1]
        if not 0 <= start < end <= old.shape[-1]:
            raise ValueError("Choose a nonempty region within the mix")
        new = old
        if replacement is not None:
            new = replacement["waveform"].to(old)
            if (
                replacement["sample_rate"] != rate
                or new.ndim != 3
                or new.shape[1] not in (1, 2)
                or new.shape[0] not in (1, old.shape[0])
                or new.shape[-1] != old.shape[-1]
            ):
                raise ValueError(
                    "Replacement must match the sample rate, length and batch of the mix or be a single aligned track"
                )
        gain = 0 if gain_db <= -96 else 10 ** (gain_db / 20)
        delta = new[..., start:end] * gain - old[..., start:end]
        fade = min(round(fade_ms * rate / 1000), (end - start) // 2)
        if fade:
            ramp = torch.linspace(0, torch.pi / 2, fade, device=old.device).sin().square()
            if start:
                delta[..., :fade] *= ramp
            if end < old.shape[-1]:
                delta[..., -fade:] *= ramp.flip(0)
        result = mix.expand_as(old).clone()
        result[..., start:end] += delta
        updated = old.clone()
        updated[..., start:end] += delta
        return io.NodeOutput({"waveform": result, "sample_rate": rate}, (result, rate, {**tracks, stem: updated}))


class SaveAudioStems(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveAudioStems",
            display_name="Save Audio Stems",
            category="audio/stems",
            inputs=[
                AudioStems.Input("stems"),
                io.String.Input("filename_prefix", default="audio/stems"),
                io.Combo.Input("format", options=["wav", "flac"]),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, stems, filename_prefix, format):
        _, rate, tracks = stems
        files = []
        for name, waveform in tracks.items():
            audio = {"waveform": waveform, "sample_rate": rate}
            files.extend(ui.AudioSaveHelper.get_save_audio_ui(audio, f"{filename_prefix}_{name}", cls, format).results)
        return io.NodeOutput(ui=ui.SavedAudios(files))


class StemFissionExtension(ComfyExtension):
    async def get_node_list(self):
        return [StemFissionLoader, StemFissionSeparate, SelectAudioStem, RemixAudioStem, SaveAudioStems]


async def comfy_entrypoint():
    return StemFissionExtension()
