# SoulX score and melody singing

Stage the Apache 2.0 [model.pt](https://huggingface.co/Soul-AILab/SoulX-Singer/tree/6a2191717ed90cc1e33e10a34f40b4f4952261a0) and [phone_set.json](https://github.com/Soul-AILab/SoulX-Singer/blob/e7cb72478bfd7fa67156db53bfc9a691cfcab314/soulxsinger/utils/phoneme/phone_set.json). Run `python -m comfy.studio.conversion.convert_soulx soul --phones phone_set.json` to verify both files and write `models/audio_encoders/soulx_svs.safetensors`.

[The graph](../comfy/studio/workflows/soulx_score.json) uses the opening phrase of the isolated HeartMuLa vocal at `input/vocals.wav`. It sings a new line from an editable score. For your own reference, align the start of the recording to the start of its score. Use a clean voice and matching phonemes. The example prompt timings are approximate.

Each score is a JSON object with four space-separated strings of equal event count. Use `duration` in seconds, `note_pitch` in MIDI notes, `note_type` (1 rest, 2 onset, 3 continuation) and `phoneme` (for example `en_S-EY1-L` for sail or `<SP>` for a pause). Allow 20 ms per frame and room for each phoneme and word boundary. Each score accepts up to 60 seconds. In melody mode supply an additional `f0` string on **both** scores, with pitch in Hz every 20 ms and zero for unvoiced frames. Melody mode replaces the note pitches with these contours.

To change lyrics or notes, connect a monophonic MIDI output to **MIDI and Phonemes to SoulX Score**. Enter one phonetic syllable per note, using `_` for sustained syllables, and connect the resulting string to the target score. Silence between notes is automatic.

On an RTX A5000, the upstream English example matched all phoneme, note, frame alignment and pitch tensors. Against the 32-step seed 42 reference with highest FP32 precision, the 6.9 s waveform matched at 65.2 dB SNR in score mode and 65.9 dB in melody mode. Peak allocated memory was 2.88 GB. The separate example graph produced 155,040 samples at 24 kHz. Verify pronunciation and timing by ear.
