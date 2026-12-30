# Vocal and instrumental separation

Put local weights in `models/audio_encoders`. Use **Load BS / Mel-Band RoFormer** with **Separate Audio into Stems**. Connect **Select Audio Stem** to audition or edit an estimate, or **Save Audio Stems** to export everything. The loader uses the native ComfyUI model manager. It does no downloads and imports no training code.

[API workflow](../comfy/studio/workflows/roformer.json) runs Duality v2 on `input/song.wav` and sends only the vocals to the karaoke model. This makes its backing estimate useful for isolating backing singers. On a full mix that estimate can also include instruments. For a dry vocal, route the same vocal track through the dereverb model and select `dry`.

## Checkpoints

Save the original files under the listed names in one directory. From the ComfyUI checkout, convert each desired variant once with the following command, replacing the last argument with the variant from the table.

```sh
python -m comfy.studio.conversion.convert_stem_fission /path/to/weights roformer_bs_317
```

| Variant | Source | Outputs |
|---|---|---|
| roformer_bs_317 | [model_bs_roformer_ep_317_sdr_12.9755.ckpt](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/model_bs_roformer_ep_317_sdr_12.9755.ckpt) | vocals, instrumental by subtraction |
| roformer_instrumental | [mel_band_roformer_instrumental_becruily.ckpt](https://huggingface.co/becruily/mel-band-roformer-instrumental/tree/3d8243b43c3174b1307e750c0ecbe2037b26784d) | instrumental, vocals by subtraction |
| roformer_duality_v2 | [melband_roformer_instvox_duality_v2.ckpt](https://huggingface.co/pcunwa/Mel-Band-Roformer-InstVoc-Duality/tree/87d482fb6a1f9d10792fa598451bb16942cc1c92) | vocals, instrumental |
| roformer_karaoke | [mel_band_roformer_karaoke_becruily.ckpt](https://huggingface.co/becruily/mel-band-roformer-karaoke/tree/e72a04155780f42da902736369f19bfded189fe8) | lead_vocals, backing |
| roformer_dereverb | [dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt](https://huggingface.co/anvuew/dereverb_mel_band_roformer/tree/cef05ad2b5b3145ea5c149d3ad5d1f8439b34d06) | dry, reverb by subtraction |

The converter checks SHA-256 before loading. The [Kijai FP16 export](https://huggingface.co/Kijai/MelBandRoFormer_comfy/tree/7dc5fa7824f1f3089a5c4b130d767004ccc1ed12) and the [Kimberley Jensen FP32 export](https://huggingface.co/denisbalon/melbandroformer-fp32.safetensors/tree/420e7970f8f03716453952ba6a9bc179f0318651) load directly from `audio_encoders` as `MelBandRoformer_fp16.safetensors` and `MelBandRoformer_fp32.safetensors`. Both predict vocals and use the residual for the instrumental stem. Checkpoint terms vary and are unspecified where the source supplies no license.

## Audio behavior

Windows span 8 seconds for single estimates and 11 seconds for dual estimates at 44.1 kHz. Overlap 2 advances half a window. Overlap 4 or 8 increases processing time and averages more predictions. Outputs retain the source duration and sample rate. Mono input is duplicated to stereo. Dual estimates can leave a residual. For an exact complementary pair use both **Select Audio Stem** outputs.

On an RTX A5000 all six networks matched [the reference implementation](https://github.com/ZFTurbo/Music-Source-Separation-Training/tree/e5e62daa94e753992a92b3388fd3a512de3eb863/models/bs_roformer) sample for sample on an eight-second stereo music and speech mixture with highest FP32 matmul precision and identical windows. ComfyUI's accelerated FP32 setting changed rounding. The comparison checks implementation fidelity. It does not rank models for sung vocals or check long-window transitions.
