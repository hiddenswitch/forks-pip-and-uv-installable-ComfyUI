# Seed-VC and YingMusic-SVC

[The comparison graph](../comfy/studio/workflows/singer_transfer.json) takes a dry `input/vocals.wav` and uses [Stem Fission Large](stem_fission.md) to isolate seconds 10–18 of `input/minimax3.wav` for an authorized singer reference. [RMVPE](vocal_pitch.md) tracks both recordings. Reuse each Singer Timbre output only with its matching model. To supply an isolated reference directly, replace node 6 with Load Audio. Use a clear sung phrase of up to 30 seconds. To correct notes, pass the source pitch through Tune Vocal Pitch.

Stage [Seed-VC 44k v2](https://huggingface.co/Plachta/Seed-VC/tree/257283f9f41585055e8f858fba4fd044e5caed6e) (GPL-3.0 model card) or [YingMusic-SVC full](https://huggingface.co/GiantAILab/YingMusic-SVC/tree/da6b73938afeb7ede4c8d93ef007af2abb04ef49) (CC BY-NC 4.0). Both use [Whisper Small](https://huggingface.co/openai/whisper-small/tree/973afd24965f72e36ca33b3055d56a652f456b4d), [CAMPPlus](https://huggingface.co/funasr/campplus/tree/4fabf087b172c8d3c2e461a824025321bfab0240) and [BigVGAN v2 44 kHz](https://huggingface.co/nvidia/bigvgan_v2_44khz_128band_512x/tree/95a9d1dcb12906c03edd938d77b9333d6ded7dfb). Run the applicable commands from your ComfyUI base directory.

```sh
python -m comfy.studio.conversion.convert_singer_transfer seed_vc seed/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth whisper-small/model.safetensors camp/campplus_cn_common.bin bigvgan/bigvgan_generator.pt
python -m comfy.studio.conversion.convert_singer_transfer yingmusic ying/YingMusic-SVC-full.pt whisper-small/model.safetensors camp/campplus_cn_common.bin bigvgan/bigvgan_generator.pt
```

Each verified file in `models/audio_encoders` contains independently offloadable content, speaker, pitch conditioning, flow and vocoder components. The 44.1 kHz mono output uses 25 s windows with one second of linear crossfade. The reference BigVGAN clips to unit range. The last incomplete 512-sample frame is zero padded. Check transients and joins before mixing.

## Qualification

Compared FP32 reference components from Seed-VC 51383efd921027683c89e5348211d93ff12ac2a8 and YingMusic-SVC 4974a80c6044c4557059548409379f6365129f88 on an RTX A5000 with identical six-second prompt, eight-second source, supplied pitch tracks, seed 42, 30 steps and guidance 0.7. Both content regulators matched exactly with shared inputs. BigVGAN reproduced the reference Seed-VC samples exactly on the same mel. End-to-end comparisons exclude the last 32 padded samples. The last two columns use the separate 36.4 s cross-singer graph.

| Model | Matched conditioning mel SNR | End-to-end waveform SNR | Median absolute pitch error on jointly voiced frames | CAMPPlus cosine to reference |
|---|---:|---:|---:|---:|
| Seed-VC | 140.7 dB | 48.5 dB | 9.2 cents | 0.861 |
| YingMusic | 142.1 dB | 43.3 dB | 9.3 cents | 0.863 |

Source cosine was 0.491. CAMPPlus also conditions both models, so similarity is not independent evidence of listener preference. Both embedded outputs reached full scale.
