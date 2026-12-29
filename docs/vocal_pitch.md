# Vocal pitch and tuning

Stage [rmvpe.pt](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/e6d0c1a17da07c33557852f9dfa2bd44cc75737d) locally. The [RVC implementation](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) uses MIT terms. See the checkpoint repository for weight terms. Convert from your ComfyUI base directory.

```bash
python -m comfy.studio.conversion.convert_rmvpe rmvpe.pt
```

Conversion verifies the digest, loads only tensors and writes a FP32 checkpoint with the 128-band HTK filter bank. Run the [API graph](../comfy/studio/workflows/vocal_pitch.json) with an isolated lead vocal in `input/vocals.wav`. A full mix may cause the estimator to follow another instrument.

The PITCH_TRACK contains Hz, voicing flags, raw peak salience and positions in source samples at 10 ms intervals. The centered analysis can include a frame exactly at the endpoint. Unvoiced frames have zero pitch. Start at 0.03 and raise the threshold if instrumental bleed produces false detections. Long recordings use 4,096-frame blocks with up to 512 context frames on each side.

Tune or Transpose Vocal Pitch adjusts a synthesis guide. It leaves the recorded audio unchanged. Strength 1 targets the nearest semitone or the current monophonic MIDI note. The guide uses integer MIDI pitches and ignores bend events and drums. Gaps retain the original contour. Transposition applies afterward, including across gaps. Unvoiced frames stay unvoiced.

The embedded graph returned 3,641 frames, including 2,085 voiced frames, on a 36.4-second HeartMuLa vocal isolated with Stem Fission Large. The RTX A5000 FP32 comparison against [Seed-VC's RMVPE implementation](https://github.com/Plachtaa/seed-vc/blob/51383efd921027683c89e5348211d93ff12ac2a8/modules/rmvpe.py) matched mel features exactly. The largest pitch difference was below 0.002 Hz.
