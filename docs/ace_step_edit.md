# Edit a recording with ACE-Step 1.5

The [example API graph](../comfy/studio/workflows/ace_step_edit.json) takes `input/song.wav`, repaints
seconds 2–5, blends 40 ms at each end of the edit and writes a float WAV.
Use a recording longer than five seconds or change both regions in the graph.
Run the graph with the [embedded client](embedded.md) or submit it to the prompt API.

Stage these files from the [pinned Comfy-Org release](https://huggingface.co/Comfy-Org/ace_step_1.5_ComfyUI_files/tree/371bb1680f8c88d8c1083f6ffb6330d3d55bff76/split_files)
under the configured models directory before going offline.

| File | Loader |
|---|---|
| `diffusion_models/acestep_v1.5_base.safetensors` | Load Diffusion Model |
| `text_encoders/qwen_0.6b_ace15.safetensors` | Load CLIP with type `ace` |
| `vae/ace_1.5_vae.safetensors` | Load VAE |

Use **VAE Encode Audio** to create the source latent. Connect all three
**Edit Music (ACE-Step 1.5)** outputs to the same sampler. The example uses
50 Euler steps, simple scheduling and CFG 5. The edit node encodes the
instruction, caption and lyrics without sampling semantic codes. For
text-to-music with semantic codes, keep using the dual encoder or all-in-one
checkpoint and the existing ACE text node.

| Task | What to change in the example |
|---|---|
| repaint | Set the same region on the edit and punch-in nodes. Use zero end to continue to the end. |
| extend | Set the length to add in seconds and switch Punch In Audio to extend. It takes the overlap from the end of the original. |
| prepend | Set the length to add and switch Punch In Audio to prepend. |
| insert | Use insert on both nodes and set the same start in seconds. Set the length to add on the edit node. |
| cover | Supply a new caption and lyrics and save the decoded audio directly. The model converts the source to 5 Hz semantic tokens and uses them for the new performance. |
| cover-nofsq | As for cover, but condition on the original 25 Hz VAE features directly. |
| lego | Choose the instrument and region. Save the decoded track directly or mix it with the original. |
| extract | Choose a track and save the decoded audio directly. This is generative extraction. Use [Stem Fission](stem_fission.md) for mixture-based separation. |
| complete | Choose a track to add to the arrangement and save the decoded result directly. |

Base supports twelve track names including backing vocals, guitar, strings,
brass and percussion. These are individual prompts. Independently generated
tracks need not sum to the input. See the [ACE-Step instructions](https://github.com/ace-step/ACE-Step-1.5/blob/2e59c9d00d62c86ddb3d3b779203a20663f001f7/acestep/constants.py).

The diffusion mask runs at 25 frames per second. Punch In Audio resamples the
render to the original rate and copies only the requested region into the
original waveform. This avoids re-encoding untouched audio. Check levels
before mastering, especially if replacing quiet passages.

**Match level** applies a constant gain to each new passage, using the
original region's RMS for replacement or the last three seconds for
extension. For insertions the reference spans up to three seconds on either side of the join. Gain is shared across channels and capped at 4×. A silent reference
or render skips RMS matching. The new passage has a −1 dBFS sample peak
ceiling. This leaves the original recording untouched outside the edit.
Disable this option to retain the render's levels for manual mixing.

## Alternative full-song and melody workflows

The [YuE2 song graph](../comfy/studio/workflows/yue2_folk.json) uses the BF16 checkpoint from
[Comfy-Org/YuE2](https://huggingface.co/Comfy-Org/YuE2/tree/8be617d5d24ce2fc5bcc6e8951363d89fe3566f4).
Put `yue2_3b_bf16.safetensors` under `models/checkpoints`. For the
[melody cover graph](../comfy/studio/workflows/yue2_cover.json) also install `sheetsage2_bf16.safetensors`
under `models/audio_encoders` and supply `input/song.wav`. The graph transcribes
the melody to ABC and uses that score to condition YuE2. Both graphs use the
32-step DPM2 settings in the native blueprints. The duration control is an
upper bound. Raise it if the log reports that sampling exhausted its token
budget. The generated arrangement may have a different length from the source.

An offline RTX A5000 run produced 82.04 seconds for the song. The cover reached
the 45-second limit on the 13-second test excerpt. For sample-aligned edits,
use the ACE workflow above. A six-second prepend or insert on that excerpt at
60 Euler steps, CFG 3 and seed 187 preserved every original sample outside the
40 ms fades. Shorter generations can produce silence. Check the new section
before accepting a take.
