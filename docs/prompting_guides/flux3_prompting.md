# FLUX 3 Image prompting

Local workflows verified 2026-12-30.

Describe the subject, action, setting, framing and lighting in natural language.
Quote lettering exactly and specify its location and appearance. For editing,
identify the target, the change, and the details to preserve. With references,
name each image by its position and explain what it contributes.

For explicit composition in bounding-box mode, follow BFL's caption-and-element layout format:
each element has an `id`, `bbox`, and `desc`; the caption references its `<id>`.
Boxes use `[top, left, bottom, right]` on a 0–1000 grid. Match the aspect ratio
to the intended layout. This is distinct from Ideogram's JSON caption schema.

Read the full [prompt reference](https://docs.bfl.ml/guides/prompting_unified_reference.md),
[basics](https://docs.bfl.ml/guides/prompting_unified_basics.md),
[style and text guide](https://docs.bfl.ml/guides/prompting_unified_style.md), and
[editing guide](https://docs.bfl.ml/guides/prompting_editing_overview.md).

## Hosted API and local workflows

BFL's hosted full FLUX 3 Image API accepts up to ten reference images. Its request
schema does not expose `seed`, `guidance`, `negative_prompt`, or
`prompt_upsampling`; unsupported fields are rejected. Those restrictions describe
that endpoint, not Klein's API or a local ComfyUI sampler.
See [generation](https://docs.bfl.ml/flux_3/flux3_image_generate.md) and
[Klein deployment](https://docs.bfl.ml/flux_3/flux3_image_klein.md) for the exact
variant.

## Expand Klein prompts offline

Klein was trained on detailed scene captions. BFL recommends its
[dedicated upsampler](https://huggingface.co/black-forest-labs/flux-3-image-klein-pup)
for short prompts and editing instructions. The built-in `Flux3PromptUpsampler`
uses the fine-tuned Qwen3.5-9B through `CLIPLoader` with type `flux3`. It reads
the request and any reference images and returns a caption. In the image
workflows, Qwen3-VL-4B encodes that caption for FLUX. For edits,
`ReferenceMultiLatent` also sends the same ordered images through the VAE.

Stage the four weights once while online with Hugging Face access to the
Klein files. For the caption alone, substitute `flux3-prompt` in this command.

```sh
comfyui models from-workflow flux3-klein-i2i
```

Use local filenames under the ComfyUI input directory. Repeat `--image` for
up to ten references in the order mentioned in the request. The first workflow
writes a text file. The two image workflows preview the caption and save a PNG.

```sh
comfyui workflows run flux3-prompt --disable-known-models \
  --prompt 'A blue ceramic cup in morning light.'
comfyui workflows run flux3-klein-t2i --disable-known-models \
  --prompt 'A small enameled red teapot on a pale blue studio backdrop.'
comfyui workflows run flux3-klein-i2i --disable-known-models \
  --image moon.jpg --image clouds.png \
  --prompt 'Keep the moon from the first image. Use the clouds from the second.'
```

The default upsampler is BF16. To use a smaller checkpoint, stage
`qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors` under
`models/text_encoders` and add
`--set 1.inputs.clip_name=qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors`
to any run. The W4A8 filename ends in `_w4a8.safetensors`.

### Layouts

The node selects one of the four [bundled system prompts](../../comfy/ldm/flux3/pup/system_prompts.json)
from the presence of references and a trailing JSON box table. Connect
`Flux3LayoutPrompt` to the prompt input or append the table directly.
The node keeps your IDs, sources and coordinates when it expands descriptions.
Text-to-image rows use `id`, `bbox` and `desc`. Edit rows use `id`, `from`,
`src_bbox`, `tgt_bbox` and `desc` with zero-based `ref_image_0` sources.
See the [bundled model card](../../comfy/ldm/flux3/pup/README.md) for the schema.

```sh
comfyui workflows run flux3-prompt --disable-known-models \
  --prompt 'A sign reading "NORTH" on a stone wall. [{"id":"sign","bbox":[125,200,600,830],"desc":"sign"}]'
```

### Sampling

The [Klein guide](https://docs.bfl.ml/flux_3/flux3_image_klein.md) specifies
16 steps/CFG 1 for Distilled and 50 steps/CFG 3.5 for Base. Klein's hosted API
adds `seed`, `steps` and `output_format`; do not apply the full model's field
restrictions to it. Train LoRAs on Base and use the appropriate inference recipe.

Earlier families retain their own instructions: [FLUX.2](bfl_flux2_prompting.md)
and [FLUX.1 Kontext](bfl_flux_prompting_kontext_i2i.md). FLUX 3 Video and Action
are separate models; this page documents Image.
