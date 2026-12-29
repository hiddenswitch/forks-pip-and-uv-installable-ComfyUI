import math

from comfy_api.latest import ComfyExtension, io
from .nodes_studio import CATEGORY, number


class MusicVideoCue(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MusicVideoCue",
            display_name="Video Soundtrack Cue",
            category=CATEGORY,
            description="Zero-based positions. End zero selects the end of the movie. Frame positions assume constant frame rate. Generate with handles and trim to the exact clip length.",
            inputs=[
                io.Video.Input("video"),
                io.Combo.Input("unit", options=["seconds", "frames"]),
                number("start", 0, 0, 2**32, 0.001),
                number("end", 0, 0, 2**32, 0.001),
                io.Int.Input("sample_rate", default=48000, min=8000, max=192000),
                number("handle_seconds", 1, 0, 60, 0.001),
            ],
            outputs=[
                io.Float.Output(display_name=n)
                for n in ("generate_seconds", "start_sample", "clip_samples", "video_samples")
            ],
        )

    @classmethod
    def execute(cls, video, unit, start, end, sample_rate, handle_seconds):
        duration = video.get_duration()
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Missing video duration")
        if unit == "frames":
            if not float(start).is_integer() or not float(end).is_integer():
                raise ValueError("Use integer frame numbers")
            fps = video.get_frame_rate()
            start = int(start) / fps
            end = int(end) / fps
        total = round(duration * sample_rate)
        first = round(start * sample_rate)
        last = round(end * sample_rate) if end else total
        if not 0 <= first < last <= total:
            raise ValueError("Choose a nonempty cue inside the video")
        length = last - first
        return io.NodeOutput(max(1.0, length / sample_rate + handle_seconds), float(first), float(length), float(total))


class CueExtension(ComfyExtension):
    async def get_node_list(self):
        return [MusicVideoCue]


async def comfy_entrypoint():
    return CueExtension()
