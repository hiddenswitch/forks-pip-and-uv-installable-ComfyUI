# Stable Audio 3 offline qualification

Stage [the pinned repack](https://huggingface.co/Comfy-Org/stable-audio-3/tree/75aad8836271cb5a5123fb58304fae5d3bb4b0f9) (Stable Audio Community license) under `models`, preserving `checkpoints` and `text_encoders`. [The API graph](../comfy/studio/workflows/stable_audio_3.json) accepts a direct prompt and needs only Medium and T5Gemma. The existing Medium and Medium Base editor blueprints can also expand prompts with a separate language model.

All six checkpoints completed embedded inference with custom nodes disabled on an RTX A5000. The default now uses FP32 for this transformer because the FP32 conditioning projection failed with half precision inputs. The audio latent grid rounds the requested 24 and 5 seconds to 23.963 and 5.016 seconds, respectively.

| Variant | Prompt | Peak at 8 steps, LCM, CFG 1 | Base peak at 50 steps, LCM, CFG 7 | Base peak at 50 steps, Euler, CFG 3 |
|---|---|---:|---:|---:|
| Medium | Example jazz trio | 0.992 | 0.918 | 1.094 |
| Small Music | Example jazz trio | 0.543 | 5.281 | 1.148 |
| Small SFX | Door slam | 0.734 | 4.022 | 0.695 |

All runs used the simple scheduler and seed 42. For the SFX test set seconds to 5 and use “A single heavy wooden door slams shut in a quiet hallway, short echo.” Start with the distilled models. The Small Base takes showed large peak excursions at the Medium Base settings. Compare at matched loudness and check peaks before integer export. This tests graph execution and signal levels, without establishing listening preference or agreement with the standalone sampler.
