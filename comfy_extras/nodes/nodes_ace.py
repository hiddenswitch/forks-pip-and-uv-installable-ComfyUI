from comfy import model_management
from comfy.text_encoders.ace_music_flash import FRAMES_PER_SECOND, SAMPLING_DEFAULTS
import comfy.sample
import comfy.samplers
import torch
from typing_extensions import override

import comfy.model_management
from comfy import node_helpers
from comfy_api.latest import ComfyExtension, IO


class TextEncodeAceStepAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TextEncodeAceStepAudio",
            category="model/conditioning/ace",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("tags", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Float.Input("lyrics_strength", default=1.0, min=0.0, max=10.0, step=0.01),
            ],
            outputs=[IO.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, clip, tags, lyrics, lyrics_strength) -> IO.NodeOutput:
        tokens = clip.tokenize(tags, lyrics=lyrics)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        conditioning = node_helpers.conditioning_set_values(conditioning, {"lyrics_strength": lyrics_strength})
        return IO.NodeOutput(conditioning)

class TextEncodeAceStepAudio15(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TextEncodeAceStepAudio1.5",
            category="model/conditioning/ace",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("tags", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Int.Input("bpm", default=120, min=10, max=300),
                IO.Float.Input("duration", default=120.0, min=0.0, max=2000.0, step=0.1),
                IO.Combo.Input("timesignature", options=['2', '3', '4', '6']),
                IO.Combo.Input("language", options=['ar', 'az', 'bg', 'bn', 'ca', 'cs', 'da', 'de', 'el', 'en', 'es', 'fa', 'fi', 'fr', 'he', 'hi', 'hr', 'ht', 'hu', 'id', 'is', 'it', 'ja', 'ko', 'la', 'lt', 'ms', 'ne', 'nl', 'no', 'pa', 'pl', 'pt', 'ro', 'ru', 'sa', 'sk', 'sr', 'sv', 'sw', 'ta', 'te', 'th', 'tl', 'tr', 'uk', 'ur', 'vi', 'yue', 'zh', 'unknown'], default='en'),
                IO.Combo.Input("keyscale", options=[f"{root} {quality}" for quality in ["major", "minor"] for root in ["C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B"]]),
                IO.Boolean.Input("generate_audio_codes", default=True, tooltip="Enable the LLM that generates audio codes. This can be slow but will increase the quality of the generated audio. Turn this off if you are giving the model an audio reference.", advanced=True),
                IO.Float.Input("cfg_scale", default=2.0, min=0.0, max=100.0, step=0.1, advanced=True),
                IO.Float.Input("temperature", default=0.85, min=0.0, max=2.0, step=0.01, advanced=True),
                IO.Float.Input("top_p", default=0.9, min=0.0, max=2000.0, step=0.01, advanced=True),
                IO.Int.Input("top_k", default=0, min=0, max=100, advanced=True),
                IO.Float.Input("min_p", default=0.000, min=0.0, max=1.0, step=0.001, advanced=True),
            ],
            outputs=[IO.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, clip, tags, lyrics, seed, bpm, duration, timesignature, language, keyscale, generate_audio_codes, cfg_scale, temperature, top_p, top_k, min_p) -> IO.NodeOutput:
        tokens = clip.tokenize(tags, lyrics=lyrics, bpm=bpm, duration=duration, timesignature=int(timesignature), language=language, keyscale=keyscale, seed=seed, generate_audio_codes=generate_audio_codes, cfg_scale=cfg_scale, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return IO.NodeOutput(conditioning)


class EmptyAceStepLatentAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="EmptyAceStepLatentAudio",
            display_name="Empty Ace Step 1.0 Latent Audio",
            category="model/latent/ace",
            inputs=[
                IO.Float.Input("seconds", default=120.0, min=1.0, max=1000.0, step=0.1),
                IO.Int.Input(
                    "batch_size", default=1, min=1, max=4096, tooltip="The number of latent images in the batch."
                ),

            ],
            outputs=[IO.Latent.Output()],
        )

    @classmethod
    def execute(cls, seconds, batch_size) -> IO.NodeOutput:
        length = int(seconds * 44100 / 512 / 8)
        latent = torch.zeros([batch_size, 8, 16, length], device=model_management.intermediate_device(), dtype=model_management.intermediate_dtype())
        return IO.NodeOutput({"samples": latent, "type": "audio"})


class EmptyAceStep15LatentAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="EmptyAceStep1.5LatentAudio",
            display_name="Empty Ace Step 1.5 Latent Audio",
            category="model/latent/ace",
            inputs=[
                IO.Float.Input("seconds", default=120.0, min=1.0, max=1000.0, step=0.01),
                IO.Int.Input(
                    "batch_size", default=1, min=1, max=4096, tooltip="The number of latent images in the batch."
                ),
            ],
            outputs=[IO.Latent.Output()],
        )

    @classmethod
    def execute(cls, seconds, batch_size) -> IO.NodeOutput:
        length = round((seconds * 48000 / 1920))
        latent = torch.zeros([batch_size, 64, length], device=model_management.intermediate_device(), dtype=model_management.intermediate_dtype())
        return IO.NodeOutput({"samples": latent, "type": "audio", "downscale_ratio_temporal": 1764})


def flash_sampling_inputs(stage):
    defaults = SAMPLING_DEFAULTS[stage]
    widget = dict(optional=True, advanced=True)
    return [
        IO.Float.Input(f"{stage}_temperature", default=defaults.temperature, min=0.05, max=2.0, step=0.05, **widget),
        IO.Int.Input(f"{stage}_top_k", default=defaults.top_k, min=1, max=1000, **widget),
        IO.Float.Input(f"{stage}_top_p", default=defaults.top_p, min=0.01, max=1.0, step=0.01, **widget),
        IO.Float.Input(f"{stage}_repetition_penalty", default=defaults.repetition_penalty, min=1.0, max=2.0, step=0.005, **widget),
        IO.Int.Input(f"{stage}_penalty_window", default=defaults.penalty_window, min=0, max=100,
                     tooltip="Number of recent tokens checked for repetition. Zero disables the penalty.", **widget),
    ]


def flash_lm_inputs(*stages):
    inputs = [item for stage in stages for item in flash_sampling_inputs(stage)]
    inputs.append(IO.Int.Input("loop_depth", default=2, min=1, max=20, optional=True, advanced=True,
                               tooltip="Number of passes through the language model's shared layers for each generated token."))
    return inputs


def flash_plan_input():
    return IO.DynamicCombo.Input("plan_mode", display_name="Plan mode", optional=True, options=[
        IO.DynamicCombo.Option("generate", flash_sampling_inputs("plan")),
        IO.DynamicCombo.Option("use supplied plan", [
            IO.String.Input("plan", default="", optional=True, multiline=True, placeholder="YAML plan",
                            tooltip="Write a plan, connect the plan output of Generate ABC, or leave it empty."),
        ]),
    ])


def flash_plan_text(plan_mode, widgets):
    if plan_mode and plan_mode["plan_mode"] == "generate":
        widgets.update({key: value for key, value in plan_mode.items() if key != "plan_mode" and value is not None})
        return ""
    return (plan_mode or {}).get("plan") or ""


def flash_sampling(widgets, *stages):
    sampling = {}
    for stage in stages:
        defaults = SAMPLING_DEFAULTS[stage]
        overrides = {field: widgets[f"{stage}_{field}"] for field in defaults._fields if f"{stage}_{field}" in widgets}
        sampling[stage] = defaults._replace(**overrides)
    return sampling


class AceMusicFlashGenerateABC(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AceMusicFlashGenerateABC", display_name="ACE Music Flash Generate ABC", category="model/conditioning/ace",
            accept_all_inputs=True,
            description="Generate an ABC score and a YAML plan. Both can be edited or connected to Generate Music.",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("caption", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Float.Input("duration", default=30, min=0.08, max=600, step=0.04),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                flash_plan_input(),
                IO.Int.Input("max_abc_tokens", default=8192, min=1, max=8192, advanced=True),
                *flash_lm_inputs("abc"),
            ], outputs=[IO.String.Output(display_name="abc"), IO.String.Output(display_name="plan")])

    @classmethod
    def execute(cls, clip, caption, lyrics, duration, seed, max_abc_tokens=8192, plan_mode=None, loop_depth=2, **widgets) -> IO.NodeOutput:
        plan = flash_plan_text(plan_mode, widgets)
        sampling = flash_sampling(widgets, "abc", "plan")
        tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, sampling=sampling, loop_depth=loop_depth)
        abc = sampling["abc"]
        ids = clip.generate(tokens, max_length=max_abc_tokens, temperature=abc.temperature, top_k=abc.top_k, top_p=abc.top_p,
                            repetition_penalty=abc.repetition_penalty, seed=seed)
        plan, abc = clip.decode(ids, skip_special_tokens=False).split("</think>\n<abc>\n", 1)
        return IO.NodeOutput(abc.removesuffix("</abc>"), plan.removeprefix("<think>").strip())


class TextEncodeAceMusicFlash(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="TextEncodeAceMusicFlash", display_name="ACE Music Flash Generate Music", category="model/conditioning/ace",
            accept_all_inputs=True,
            description="Generate music tokens and conditioning with ACE Music v1 Flash (https://acemusic.ai). Connect seconds to Empty ACE Music Flash Latent Audio.",
            inputs=[
                IO.Clip.Input("clip"),
                IO.String.Input("caption", multiline=True, dynamic_prompts=True),
                IO.String.Input("lyrics", multiline=True, dynamic_prompts=True),
                IO.Float.Input("duration", default=30, min=0.08, max=600, step=0.04, tooltip="Maximum duration in seconds. The song can finish earlier."),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Boolean.Input("use_abc", display_name="generate missing ABC", default=False, advanced=True,
                                 tooltip="Generate a score here if the ABC input is empty."),
                flash_plan_input(),
                IO.String.Input("abc", default="", multiline=True, optional=True,
                                tooltip="Connect Generate ABC, paste a score, or leave empty for music without a score."),
                *flash_lm_inputs("music", "abc"),
            ], outputs=[IO.Conditioning.Output(), IO.Float.Output(display_name="seconds")])

    @classmethod
    def execute(cls, clip, caption, lyrics, duration, seed, use_abc=False, plan_mode=None, abc="", loop_depth=2, **widgets) -> IO.NodeOutput:
        plan = flash_plan_text(plan_mode, widgets)
        tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc,
                               sampling=flash_sampling(widgets, "music", "plan", "abc"), loop_depth=loop_depth)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        return IO.NodeOutput(conditioning, conditioning[0][1]["audio_codes"].shape[-1] / FRAMES_PER_SECOND)


class EmptyAceMusicFlashLatentAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="EmptyAceMusicFlashLatentAudio", display_name="Empty ACE Music Flash Latent Audio", category="model/latent/ace",
            inputs=[IO.Float.Input("seconds", default=30, min=0.04, max=600, step=0.04),
                    IO.Int.Input("batch_size", default=1, min=1, max=4096)],
            outputs=[IO.Latent.Output()])

    @classmethod
    def execute(cls, seconds, batch_size) -> IO.NodeOutput:
        latent = torch.zeros((batch_size, 128, max(1, round(seconds * FRAMES_PER_SECOND))),
                             device=model_management.intermediate_device(), dtype=model_management.intermediate_dtype())
        return IO.NodeOutput({"samples": latent, "type": "audio", "downscale_ratio_temporal": 1920})


class SampleAceMusicFlash(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SampleAceMusicFlash", display_name="ACE Music Flash Sampler", category="sampling/audio", is_deprecated=True,
            inputs=[
                IO.Model.Input("model"), IO.Conditioning.Input("conditioning"),
                IO.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                IO.Combo.Input("sampler", options=["ab3", "euler"]),
                IO.Int.Input("steps", default=15, min=1, max=1000),
            ], outputs=[IO.Latent.Output()])

    @classmethod
    def execute(cls, model, conditioning, seed, sampler, steps) -> IO.NodeOutput:
        frames = conditioning[0][1]["audio_codes"].shape[-1]
        latent = torch.zeros((1, 128, frames), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent, seed)
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
        samples = comfy.sample.sample_custom(model, noise, 1., comfy.samplers.sampler_object(sampler), sigmas,
                                             conditioning, [], latent, seed=seed)
        return IO.NodeOutput({"samples": samples, "type": "audio", "sample_rate": 48000})


class ReferenceAudio(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ReferenceTimbreAudio",
            display_name="Set Reference Audio",
            category="model/conditioning",
            is_experimental=True,
            description="This node sets the reference audio for ace step 1.5",
            inputs=[
                IO.Conditioning.Input("conditioning"),
                IO.Latent.Input("latent", optional=True),
            ],
            outputs=[
                IO.Conditioning.Output(),
            ]
        )

    @classmethod
    def execute(cls, conditioning, latent=None) -> IO.NodeOutput:
        if latent is not None:
            conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_audio_timbre_latents": [latent["samples"]]}, append=True)
        return IO.NodeOutput(conditioning)

class AceStep15Edit(IO.ComfyNode):
    tracks = ["woodwinds", "brass", "fx", "synth", "strings", "percussion", "keyboard", "guitar", "bass", "drums", "backing_vocals", "vocals"]

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="AceStep15Edit", display_name="Edit Music (ACE-Step 1.5)", category="audio/music",
            description="Use ACE-Step 1.5 Base for track generation, extraction and completion. Repaint, extend, insert or cover with Base or Turbo. Cover uses semantic tokens. Cover-nofsq keeps the source latents. End 0 selects the end of the source.",
            inputs=[
                IO.Clip.Input("clip"), IO.Latent.Input("source"),
                IO.Combo.Input("task", options=["repaint", "extend", "prepend", "insert", "cover", "cover-nofsq", "lego", "extract", "complete"]),
                IO.Combo.Input("track", options=cls.tracks, default="vocals", tooltip="Target instrument for lego, extract or complete."),
                IO.String.Input("caption", multiline=True), IO.String.Input("lyrics", multiline=True),
                IO.Float.Input("start_seconds", default=0, min=0, max=600, step=0.04, tooltip="Insertion point or start of repaint or lego region."),
                IO.Float.Input("end_seconds", default=0, min=0, max=600, step=0.04),
                IO.Float.Input("extend_seconds", default=10, min=0.04, max=600, step=0.04, tooltip="Duration to append, prepend or insert."),
                IO.String.Input("language", default="en"),
            ],
            outputs=[IO.Conditioning.Output(display_name="positive"), IO.Conditioning.Output(display_name="negative"), IO.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, source, task, track, caption, lyrics, start_seconds, end_seconds, extend_seconds, language):
        from comfy.ldm.ace.ace_step15 import get_silence_latent

        samples = source["samples"]
        if samples.ndim != 3 or samples.shape[1] != 64 or not samples.shape[-1]:
            raise ValueError("Encode the source audio with the ACE-Step 1.5 VAE")
        frames = samples.shape[-1]
        start, end = 0, frames
        if task in ("extend", "prepend", "insert"):
            start = {"extend": frames, "prepend": 0, "insert": round(start_seconds * 25)}[task]
            added = round(extend_seconds * 25)
            if not 0 <= start <= frames or added <= 0:
                raise ValueError("Select an insertion point inside the recording and a positive duration")
            end = start + added
            gap = get_silence_latent(end, samples.device)[..., start:].to(samples)
            samples = torch.cat([samples[..., :start], gap.expand(samples.shape[0], -1, -1), samples[..., start:]], dim=-1)
        elif task in ("repaint", "lego"):
            start = round(start_seconds * 25)
            end = round(end_seconds * 25) if end_seconds else frames
        if not 0 <= start < end <= samples.shape[-1]:
            raise ValueError("Select a nonempty region inside the source audio")

        mask = samples.new_zeros((samples.shape[0], 1, samples.shape[-1]))
        mask[..., start:end] = 1
        context = samples
        latent = {"type": "audio"}
        if task in ("repaint", "extend", "prepend", "insert"):
            context = torch.where(mask.bool(), get_silence_latent(samples.shape[-1], samples.device).to(samples), samples)
            latent.update(samples=samples, noise_mask=mask)
        else:
            latent["samples"] = torch.zeros_like(samples)

        name = track.upper()
        instructions = {
            **dict.fromkeys(("repaint", "extend", "prepend", "insert"), "Repaint the mask area based on the given conditions:"),
            **dict.fromkeys(("cover", "cover-nofsq"), "Generate audio semantic tokens based on the given conditions:"),
            "lego": f"Generate the {name} track based on the audio context:",
            "extract": f"Extract the {name} track from the audio:",
            "complete": f"Complete the input track with {name}:",
        }
        tokens = clip.tokenize(caption, lyrics=lyrics, language=language, duration=samples.shape[-1] / 25,
                               ace_instruction=instructions[task], generate_audio_codes=False)
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        positive = node_helpers.conditioning_set_values(conditioning, {"ace_source": context, "ace_mask": mask, "ace_cover": task == "cover"})
        negative = [[torch.zeros_like(emb), metadata.copy()] for emb, metadata in positive]
        return IO.NodeOutput(positive, negative, latent)


class AceExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            TextEncodeAceStepAudio,
            EmptyAceStepLatentAudio,
            TextEncodeAceStepAudio15,
            EmptyAceStep15LatentAudio,
            ReferenceAudio,
            AceStep15Edit,
            AceMusicFlashGenerateABC,
            TextEncodeAceMusicFlash,
            EmptyAceMusicFlashLatentAudio,
            SampleAceMusicFlash,
        ]


async def comfy_entrypoint() -> AceExtension:
    return AceExtension()
