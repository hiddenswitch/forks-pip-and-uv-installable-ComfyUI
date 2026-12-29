import torch

from comfy.audio import fade_audio_delta
from comfy.cmd import folder_paths
from comfy.ldm.deformer.pipeline import SOURCES, DeFormerSeparator
from comfy.ldm.htdemucs.pipeline import STEMS as DEMUCS_STEMS, DemucsSeparator
from comfy.ldm.roformer.pipeline import PRESETS, RoFormerSeparator
from comfy.ldm.stem_fission.pipeline import MODELS, QUALITY, StemSeparator
from comfy_api.latest import ComfyExtension, io, ui

SeparatorModel = io.Custom("STEM_FISSION")
AudioStems = io.Custom("AUDIO_STEMS")
FISSION_STEMS = list(dict.fromkeys(name for model in MODELS.values() for name in model.stems))
ROFORMER_STEMS = [name for _, _, outputs, residual in PRESETS.values() for name in (*outputs, residual) if name]
STEMS = list(dict.fromkeys([*FISSION_STEMS, *SOURCES, *ROFORMER_STEMS, *DEMUCS_STEMS]))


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
                    options=["all", *FISSION_STEMS],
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


class DeFormerLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DeFormerLoader",
            display_name="Load DeFormer",
            category="audio/stems",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        p
                        for p in folder_paths.get_filename_list("audio_encoders")
                        if p.endswith(".safetensors") and "deformer" in p.lower()
                    ],
                ),
                io.Combo.Input(
                    "target",
                    options=["all", *SOURCES],
                    tooltip="Choose one instrument to skip the other eleven decoder passes.",
                ),
                io.Combo.Input(
                    "precision",
                    options=["default", "low_memory", "float32"],
                    tooltip="Default matches reference BF16 on supported CUDA devices. Low memory splits independent attention batches and can change rounding.",
                ),
            ],
            outputs=[SeparatorModel.Output()],
        )

    @classmethod
    def execute(cls, model_name, target, precision):
        path = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(DeFormerSeparator.load(path, target, precision))


class HTDemucsLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="HTDemucsLoader",
            display_name="Load HTDemucs",
            category="audio/stems",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        p
                        for p in folder_paths.get_filename_list("audio_encoders")
                        if p.endswith(".safetensors") and "htdemucs" in p.lower()
                    ],
                ),
                io.Combo.Input(
                    "target",
                    options=["all", *DEMUCS_STEMS],
                    tooltip="The FT model can skip unneeded specialists. Guitar and piano require 6s.",
                ),
            ],
            outputs=[SeparatorModel.Output()],
        )

    @classmethod
    def execute(cls, model_name, target):
        path = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(DemucsSeparator.load(path, target))


class RoFormerSeparatorLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RoFormerSeparatorLoader",
            display_name="Load BS / Mel-Band RoFormer",
            category="audio/stems",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=[
                        p
                        for p in folder_paths.get_filename_list("audio_encoders")
                        if p.endswith(".safetensors") and "roformer" in p.lower()
                    ],
                ),
                io.Combo.Input(
                    "overlap",
                    options=["2", "4", "8"],
                    tooltip="More overlapping windows take longer and smooth transitions.",
                ),
            ],
            outputs=[SeparatorModel.Output()],
        )

    @classmethod
    def execute(cls, model_name, overlap):
        path = folder_paths.get_full_path_or_raise("audio_encoders", model_name)
        return io.NodeOutput(RoFormerSeparator.load(path, int(overlap)))


class StemFissionSeparate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="StemFissionSeparate",
            display_name="Separate Audio into Stems",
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
        return io.NodeOutput(
            (
                waveform.cpu().float(),
                rate,
                {k: torch.stack(v) for k, v in tracks.items()},
            )
        )


class SelectAudioStem(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SelectAudioStem",
            display_name="Select Audio Stem",
            category="audio/stems",
            search_aliases=["karaoke", "instrumental", "acapella"],
            inputs=[AudioStems.Input("stems"), io.Combo.Input("stem", options=STEMS)],
            outputs=[
                io.Audio.Output(display_name="isolated"),
                io.Audio.Output(display_name="mix minus stem"),
            ],
        )

    @classmethod
    def execute(cls, stems, stem):
        mix, rate, tracks = stems
        if stem not in tracks:
            raise ValueError(f"Requested {stem}. Available stems: {', '.join(tracks)}")
        selected = tracks[stem]
        return io.NodeOutput(
            {"waveform": selected, "sample_rate": rate},
            {"waveform": mix - selected, "sample_rate": rate},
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
                io.Float.Input(
                    "gain_db",
                    default=0.0,
                    min=-96.0,
                    max=24.0,
                    step=0.1,
                    tooltip="-96 mutes the stem.",
                ),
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
        fade_audio_delta(delta, round(fade_ms * rate / 1000), start > 0, end < old.shape[-1])
        result = mix.expand_as(old).clone()
        result[..., start:end] += delta
        updated = old.clone()
        updated[..., start:end] += delta
        return io.NodeOutput(
            {"waveform": result, "sample_rate": rate},
            (result, rate, {**tracks, stem: updated}),
        )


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
        return [
            StemFissionLoader,
            DeFormerLoader,
            RoFormerSeparatorLoader,
            HTDemucsLoader,
            StemFissionSeparate,
            SelectAudioStem,
            RemixAudioStem,
            SaveAudioStems,
        ]


async def comfy_entrypoint():
    return StemFissionExtension()
