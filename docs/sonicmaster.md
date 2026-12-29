# SonicMaster restoration and mastering

Stage [SonicMaster](https://huggingface.co/amaai-lab/SonicMaster/tree/93c7fa73c4dd446c9e656af34524b5f6a416afda) (Apache 2.0), [Stable Audio Open 1.0 VAE](https://huggingface.co/stabilityai/stable-audio-open-1.0/tree/f21265c1e2710b3bd2386596943f0007f55f802e/vae) (Stability AI license) and [FLAN-T5 Large tokenizer](https://huggingface.co/google/flan-t5-large/tree/0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a) (Apache 2.0). Run from your ComfyUI base directory.

```sh
python -m comfy.studio.conversion.convert_sonicmaster sonic/model.safetensors sao/vae/diffusion_pytorch_model.safetensors flan/tokenizer.json
```

This verifies all three files and packs the text encoder included in SonicMaster, the flow model and the Oobleck VAE into `models/audio_encoders/sonicmaster.safetensors`. They offload independently. Queue [the example](../comfy/studio/workflows/sonicmaster.json) with `input/heartmula.wav`. Use a short instruction addressing one problem. Compare at matched loudness before accepting the result. Mix zero bypasses processing. Any positive mix yields stereo at 44.1 kHz.

The default uses ten deterministic Euler steps, guidance 1 and conditioning from the preceding window. The decoder emits 1,320,960 samples for a 30-second input. Each crossfade starts on the source's 20-second grid to avoid cumulative drift. The final output retains the resampled input length. As upstream does, the next window receives a clipped conditioning signal. The float WAV retains peaks above unity for later gain adjustment. The test song peaked at 1.287. Leave headroom before integer export.

Against [infer_single](https://github.com/AMAAI-Lab/SonicMaster/tree/ab32b2d456e461b6bbc188d666caf2eabefa2f31) on an RTX A5000 at highest FP32 matmul precision, the 36.4 s example matched both encoded windows exactly. Processed latent SNR measured 137.2 and 116.3 dB. With the same hard clip for comparison, the first 20 seconds measured 59.1 dB waveform SNR. Peak allocated memory was 7.49 GB. These comparisons precede the adjusted crossfade.
