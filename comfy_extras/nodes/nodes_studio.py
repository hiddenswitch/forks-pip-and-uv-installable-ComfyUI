import json

from comfy.studio import effects, master, timeline
from comfy_api.latest import ComfyExtension, io
from .nodes_stem_fission import AudioStems

Timeline = io.Custom("AUDIO_TIMELINE")
CATEGORY = "audio/studio"


def units():
    return io.Combo.Input("unit", options=["seconds", "samples", "beats", "bars"])


def number(name, value, low, high, step=0.1):
    return io.Float.Input(name, default=value, min=low, max=high, step=step)


class MusicTimeline(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicTimeline",
            display_name="New Audio Timeline",
            category=CATEGORY,
            inputs=[
                io.Int.Input("sample_rate", default=48000, min=8000, max=192000),
                number("bpm", 120, 10, 600),
                io.Int.Input("beats_per_bar", default=4, min=1, max=32),
            ],
            outputs=[Timeline.Output()],
        )

    @classmethod
    def execute(cls, sample_rate, bpm, beats_per_bar):
        return io.NodeOutput(dict(rate=sample_rate, bpm=bpm, meter=beats_per_bar, clips=[]))


class MusicClip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicClip",
            display_name="Place Audio Clip",
            category=CATEGORY,
            description="Clips with the same track name sum together. Positions are zero-based. Duration zero uses the rest of the source. Automation overrides static controls in clip-relative units.",
            inputs=[
                Timeline.Input("arrangement"),
                io.Audio.Input("audio"),
                io.String.Input("track", default="lead"),
                units(),
                number("start", 0, 0, 2**40, 0.001),
                number("offset", 0, 0, 2**40, 0.001),
                number("duration", 0, 0, 2**40, 0.001),
                number("gain_db", 0, -120, 36),
                number("pan", 0, -1, 1, 0.01),
                number("fade_in_ms", 0, 0, 600000),
                number("fade_out_ms", 0, 0, 600000),
                io.String.Input("automation", default="{}", multiline=True),
            ],
            outputs=[Timeline.Output()],
        )

    @classmethod
    def execute(
        cls, arrangement, audio, track, unit, start, offset, duration, gain_db, pan, fade_in_ms, fade_out_ms, automation
    ):
        return io.NodeOutput(
            timeline.add_clip(
                arrangement,
                audio,
                track,
                start,
                offset,
                duration,
                unit,
                gain_db,
                pan,
                fade_in_ms,
                fade_out_ms,
                automation,
            )
        )


class RenderMusicTimeline(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RenderMusicTimeline",
            display_name="Render Mix and Synchronized Tracks",
            category=CATEGORY,
            description="Duration zero renders through the final clip. Longer ranges add silence. No clipping or gain adjustment.",
            inputs=[Timeline.Input("arrangement"), units(), number("duration", 0, 0, 2**40, 0.001)],
            outputs=[io.Audio.Output(display_name="mix"), AudioStems.Output(display_name="tracks")],
        )

    @classmethod
    def execute(cls, arrangement, unit, duration):
        return io.NodeOutput(*timeline.render(arrangement, duration, unit))


class MusicEQ(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicEQ",
            display_name="Parametric EQ",
            category=CATEGORY,
            inputs=[
                io.Audio.Input("audio"),
                number("frequency_hz", 1000, 10, 96000),
                number("gain_db", 0, -36, 36),
                number("q", 0.707, 0.05, 40, 0.01),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, frequency_hz, gain_db, q):
        return io.NodeOutput(effects.equalize(audio, frequency_hz, gain_db, q))


class MusicDynamics(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicDynamics",
            display_name="Compressor and Gate",
            category=CATEGORY,
            description="Stereo-linked gain control. Connect an optional key signal for sidechain ducking or keyed gating.",
            inputs=[
                io.Audio.Input("audio"),
                io.Combo.Input("mode", options=["compressor", "gate"]),
                number("threshold_db", -18, -100, 12),
                number("ratio", 3, 1, 100),
                number("attack_ms", 10, 0, 1000),
                number("release_ms", 120, 0, 5000),
                number("makeup_db", 0, -36, 36),
                io.Audio.Input("sidechain", optional=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, mode, threshold_db, ratio, attack_ms, release_ms, makeup_db, sidechain=None):
        return io.NodeOutput(
            effects.dynamics_insert(audio, sidechain, mode, threshold_db, ratio, attack_ms, release_ms, makeup_db)
        )


class MusicEffect(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicEffect",
            display_name="Delay, Reverb, Saturation or Width",
            category=CATEGORY,
            description="Reverb uses a supplied mono or stereo impulse response, or a generated diffuse tail. Pad the source to leave room for tails.",
            inputs=[
                io.Audio.Input("audio"),
                io.Combo.Input("effect", options=["delay", "reverb", "saturation", "stereo width"]),
                number("mix", 0.2, 0, 1, 0.01),
                number("delay_ms", 250, 1, 10000),
                number("feedback", 0.35, -0.95, 0.95, 0.01),
                number("decay_seconds", 1.4, 0.01, 20, 0.01),
                number("drive_db", 3, 0, 48),
                number("width", 1, 0, 3, 0.01),
                io.Audio.Input("impulse", optional=True),
            ],
            outputs=[io.Audio.Output()],
        )

    @classmethod
    def execute(cls, audio, effect, mix, delay_ms, feedback, decay_seconds, drive_db, width, impulse=None):
        return io.NodeOutput(
            effects.space(audio, effect, mix, delay_ms, feedback, decay_seconds, drive_db, width, impulse)
        )


class MusicMaster(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicMaster",
            display_name="Meter and Master Audio",
            category=CATEGORY,
            description="Gated integrated LUFS and 4x true peak. Normalization without limiting respects headroom. Peak control reserves 0.15 dB for meter differences.",
            inputs=[
                io.Audio.Input("audio"),
                io.Combo.Input("mode", options=["measure", "normalize", "limit", "normalize and limit"]),
                number("target_lufs", -14, -60, 0),
                number("ceiling_dbtp", -1, -24, 0),
                number("release_ms", 100, 1, 2000),
            ],
            outputs=[io.Audio.Output(), io.String.Output(display_name="report_json")],
        )

    @classmethod
    def execute(cls, audio, mode, target_lufs, ceiling_dbtp, release_ms):
        result, report = master.master(audio, mode, target_lufs, ceiling_dbtp, release_ms)
        return io.NodeOutput(result, json.dumps(report, indent=2, allow_nan=False))


class StudioExtension(ComfyExtension):
    async def get_node_list(self):
        return [MusicTimeline, MusicClip, RenderMusicTimeline, MusicEQ, MusicDynamics, MusicEffect, MusicMaster]


async def comfy_entrypoint():
    return StudioExtension()
