# Offline polyphonic transcription

Convert the Apache 2.0 [Spotify Basic Pitch ICASSP 2022 model](https://github.com/spotify/basic-pitch/tree/fa5997af0a8210982619003269994a1be25eddf3) once using the installed package. The converter verifies the exact model digest before reading its embedded tensors. Runtime inference uses native PyTorch and the ComfyUI model manager.

```bash
curl -fL https://raw.githubusercontent.com/spotify/basic-pitch/fa5997af0a8210982619003269994a1be25eddf3/basic_pitch/saved_models/icassp_2022/nmp.onnx -o nmp.onnx
python -m comfy.studio.conversion.convert_basic_pitch nmp.onnx --destination models/audio_encoders
```

The converter verifies the SHA-256 before extracting convolution, CQT and normalization tensors. For one pitched part, connect **Load Basic Pitch** and **Load Audio** to **Audio to MIDI (Basic Pitch)**, then **Save MIDI**. The JSON score stores zero-based start and exclusive end sample positions, MIDI note numbers, velocities, and bend changes as pairs of sample position and cents. The program is zero-based. Use the BPM output of [Beat This!](beat_this.md) for a constant tempo or enter it manually. This sets the MIDI clock without quantizing notes. Raise the thresholds or minimum note duration to remove quiet or brief false detections.

The [stem transcription graph](../comfy/studio/workflows/stems_to_midi.json) uses [DeFormer M](deformer.md) to separate `song.wav`, then writes one file per track in the output MIDI directory. You can connect another stem collection instead. Files use 960 ticks per quarter note and preserve trailing silence. With bends enabled, simultaneous notes receive separate melodic channels and a nine-semitone pitch wheel range. Disable bends for players without pitch range support or passages exceeding 15 simultaneous voices. Drum and effects files contain pitched estimates, not mapped percussion. Leakage can trigger notes even on absent instruments. Review these parts before arranging.

On an RTX A5000, the 13-second offline graph produced 12 independently readable MIDI files of equal duration. With identical 22.05 kHz inputs, all 24 piano notes matched the official ONNX pipeline in pitch, boundaries and velocity. On a denser 44.4-second ACE Music Flash mix both models produced 297 notes, 292 matching across those four fields. These comparisons measure implementation agreement. They do not measure musical accuracy against a human transcription.
