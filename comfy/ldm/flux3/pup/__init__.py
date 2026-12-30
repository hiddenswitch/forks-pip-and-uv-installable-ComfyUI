"""FLUX.3 Klein prompt upsampling with the native Qwen3.5 encoder."""
import io
import json
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .... import utils
from . import bbox


@lru_cache(maxsize=1)
def system_prompts():
    return json.loads(Path(__file__).with_name("system_prompts.json").read_text(encoding="utf-8"))


def _prepare_image(tensor, count):
    # Match BFL's pup.py reference policy before Qwen's vision processor.
    height, width = tensor.shape[:2]
    if min(width, height) < 1 or max(width, height) > min(width, height) * 200:
        raise ValueError(f"Invalid reference size {width}x{height}. Maximum aspect ratio is 200:1.")
    pixels = tensor.detach().float().mul(255).clamp_(0, 255).byte().cpu().numpy()
    image = Image.fromarray(pixels)
    if image.mode == "RGBA":
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("RGB")
    limit = {1: 1024, 2: 724}.get(count, 512) ** 2
    w, h = (max(32, round(side / 32) * 32) for side in image.size)
    if w * h > limit:
        scale = math.sqrt(width * height / limit)
        w, h = (max(32, math.floor(side / scale / 32) * 32) for side in image.size)
        if w * h > limit:
            if w == 32:
                h = limit // w // 32 * 32
            else:
                w = limit // h // 32 * 32
    if image.size != (w, h):
        image = image.resize((w, h), Image.Resampling.LANCZOS)
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=92)
        with Image.open(buffer) as rgb:
            return utils.pil2tensor(rgb)


def prepare(prompt, images):
    if len(images) > 10:
        raise ValueError("FLUX 3 Klein prompt upsampling supports up to ten reference images")
    task = "i2i" if images else "t2i"
    locked = None
    if layout := bbox.detect(prompt):
        caption, locked = layout
        task += "_bbox"
        prompt = bbox.upsampling_input(caption, locked)
    if images:
        if locked:
            prompt = ("Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n"
                      f"User editing instruction: {prompt}\n"
                      "Decide the edit, imagine the target image, and output the annotation record.")
        else:
            prompt = ("Reference images follow in order (the first image, the second image, ...).\n"
                      f"User request: {prompt}\nOutput the caption.")
    references = [_prepare_image(image, len(images)) for image in images]
    return system_prompts()[task], prompt, references, locked
