# Offline song generation and editing

Run these API prompts with the built-in nodes. Place the model files under the indicated folders in `models` and restart or refresh discovery. Each example saves floating-point WAV. Stage all files before disconnecting. The workflows were run with custom nodes disabled and Hugging Face offline mode enabled on an RTX A5000.

| Workflow | Weights | Observed result |
| --- | --- | --- |
| [ACE Music V1 Flash](../comfy/studio/workflows/ace_music_flash.json) | [INT8 ConvRot checkpoint](https://huggingface.co/Comfy-Org/ACE-Music-V1-Flash/tree/1979a25ee34ef091fe5db38db08f4d6ad0649d0f/checkpoints) | 44.40 s stereo at 48 kHz for a 45 s request using seed 42 |
| [Two Flash takes](../comfy/studio/workflows/ace_music_takes.json) | Same checkpoint, shared loader | Seed 42 reproduced the single-take WAV byte for byte. Seed 187 returned 44.76 s |
| [MiniMax Music 3](../comfy/studio/workflows/minimax_music3.json) | [FP16 DiT, pruned BF16 text encoder and DAV](https://huggingface.co/Comfy-Org/MiniMax-Music-3/tree/9e364ccd290a401561091fb441ed19cd7de92550) | 36.12 s stereo at 44.1 kHz with a 60 s ceiling |
| [YuE2 folk song](../comfy/studio/workflows/yue2_folk.json) and [score-guided cover](../comfy/studio/workflows/yue2_cover.json) | [YuE2](https://huggingface.co/Comfy-Org/YuE2) | 82.04 s generated folk song. The cover reached the 45 s limit |
| [ACE-Step 1.5 XL Base edit](../comfy/studio/workflows/ace_step_xl_edit.json) | [XL Base BF16](https://huggingface.co/Comfy-Org/ACE-Step-1.5/tree/371bb1680f8c88d8c1083f6ffb6330d3d55bff76/split_files/diffusion_models) and the [ACE edit](ace_step_edit.md) encoder and VAE | Replaced seconds 6–9 of a 13 s stereo recording. Samples outside that interval matched exactly at 44.1 kHz |

## Choosing a take

Flash and MiniMax use the same four lyric lines and jazz-pop description so you can compare arrangements. Change both caption and lyrics in **each** text node when using the two-take example. Set different seeds for planning and diffusion across takes. The Flash examples run 15 Euler steps at CFG 1.0. The MiniMax example uses 30 Euler steps at CFG 1.7. A duration limit can end a take mid-phrase. Check the ending and leave room for an outro.

Check levels before integer export. The first Flash take reached a sample peak of 1.196, above full scale. The second peaked at 0.980 and MiniMax at 0.982. Lower the first take by at least 1.56 dB before conversion and measure true peak after any resampling. The observed peak and duration do not measure vocal quality.

The XL graph reads `song.wav` and runs 60 Euler steps at CFG 3 with seed 187. The final punch-in applies a 40 ms transition within the edit. Direct XL sampling also completed prepend, extend, insert, cover, cover without FSQ, extraction, track generation and completion. Use the matching waveform edit mode for timeline changes. A VAE round trip by itself can change untouched audio.

## Checkpoint verification

Save [music_models.sha256](music_models.sha256) locally. Run `sha256sum -c music_models.sha256` from the models directory to verify the five Flash, MiniMax and XL generator files. For a subset, select the corresponding lines first. Move the XL file from the repository's `split_files/diffusion_models` to `models/diffusion_models`.
