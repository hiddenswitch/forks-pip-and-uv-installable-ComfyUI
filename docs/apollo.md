# Apollo music restoration

[Apollo](https://github.com/JusperLee/Apollo/tree/e84bcacc59d5455f05d86a5c97dd4aeb3c14dbb6) estimates missing spectral content in compressed music. The project lists CC BY-SA 4.0. Download [pytorch_model.bin](https://huggingface.co/JusperLee/Apollo/tree/c68bd80fdd9c0d93d2f4a833cb154624f660a561), then run the conversion once from this checkout.

```sh
python -m comfy.studio.conversion.convert_stem_fission /path/to/download apollo
```

Use **Load Apollo** to open `models/audio_encoders/apollo.safetensors`. Connect it to **Restore Compressed Music (Apollo)**. The [example graph](../comfy/studio/workflows/apollo.json) reads `input/compressed.wav` and writes a floating-point WAV. It operates locally on mono or stereo audio, resampling to 44.1 kHz for inference and returning the original channel count, length and sample rate. Longer tracks use half-overlapping windows. Reduce the window if GPU memory is limited.

Audition against the input. Strength 0 bypasses processing, 0.5 blends equal amounts of dry and restored audio and 1 uses only the estimate. Check peaks before encoding to integer PCM.

On an A5000, the native network matched the reference exactly for a six-second stereo clip with highest FP32 matrix precision. In a separate test, we encoded a 13-second excerpt of [Vibe Ace by Kevin MacLeod](https://freemusicarchive.org/music/Kevin_MacLeod/Jazz_Sampler/Vibe_Ace) at 64 kbps MP3 and processed the decoded waveform with the example graph. Log magnitude RMS error against the original fell from 7.06 to 4.56 dB (2048-point Hann, hop 512, spectrum scaling, floor −100 dB). Waveform SNR fell from 22.82 to 12.92 dB. Restoration changes phase and levels and cannot recover the original samples exactly. These numbers describe one clip.
