# SoulX singing voice conversion

Stage the Apache 2.0 [SoulX-Singer model-svc.pt](https://huggingface.co/Soul-AILab/SoulX-Singer/tree/6a2191717ed90cc1e33e10a34f40b4f4952261a0) and [Whisper Base model.safetensors](https://huggingface.co/openai/whisper-base/tree/e37978b90ca9030d5170a5c07aadb050351a65bb). From your ComfyUI base directory run

```sh
python -m comfy.studio.conversion.convert_soulx soul whisper-base/model.safetensors
```

The converter checks both hashes and creates `models/audio_encoders/soulx_svc.safetensors`. Install [RMVPE](vocal_pitch.md) and put a clean isolated vocal in `input/vocals.wav`. The [example](../comfy/studio/workflows/soulx_svc.json) derives a six-second singer reference from that vocal and produces a separate harmony three semitones above it. Replace node 5 with a different authorized singer recording up to 30 seconds for timbre transfer. Reuse node 7 for multiple takes. Route MIDI into Tune Vocal Pitch and increase strength for note-guided tuning.

Whisper, the singing flow and Vocos use separate model patchers. Long inputs split preferentially in unvoiced regions with half a second of context. Output is mono at 24 kHz. Check joins on sustained vowels. An interval transposition can go out of key, so use a scored guide for diatonic harmonies.

On an RTX A5000 at highest FP32 matmul precision, an eight-second clip and six-second reference from a generated song matched [the original 32-step implementation](https://github.com/Soul-AILab/SoulX-Singer/tree/e7cb72478bfd7fa67156db53bfc9a691cfcab314) at seed 42 and guidance 3. Reference mel features matched exactly, generated mel SNR was 110.7 dB and waveform SNR was 67.6 dB. The embedded graph returned 873,600 samples for the 36.4 s vocal. RMVPE measured a median shift of 3.006 semitones and a median absolute error of 6.4 cents over 2,073 jointly voiced frames. The float peak was 1.028. These checks do not measure singer identity.
