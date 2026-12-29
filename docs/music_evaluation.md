# Repeatable music evaluation

Use the same bank, sample rate and source tracks when comparing models. Stage the [SoundFont bank](music_render.md) for fixture creation and run the following commands. Choose a new output directory for each collection. The generator writes stereo float WAV files at 44.1 kHz and sample-timed scores for each part.

```sh
python -m comfy.studio.music_evaluation /path/to/collection --soundfont models/soundfonts/TimGM6mb.sf2 --bars 4
python -m comfy.studio.music_evaluation /path/to/collection --model models/audio_encoders/htdemucs.safetensors
python -m comfy.studio.music_evaluation /path/to/collection --model models/audio_encoders/stem-fission-v1-Large.safetensors --quality highest
```

The seven pieces use a shared original progression with different instrument programs, tempos, timing and drum patterns. Add independent recordings as `collection/name/mix.wav` with synchronized `drums.wav`, `bass.wav`, `other.wav` and optionally `vocals.wav`. The synthetic collection has no singing and is unsuitable for rating vocal separation. Use a longer bar count to check memory and window transitions. Run a fresh process for each checkpoint.

Each JSON line reports inference seconds, wall time divided by track duration, process peak CUDA allocation and metrics for each available reference. The first measurement includes loading. Use repeated copies of the same material for cold and warm comparisons. SDR measures waveform fidelity. SI-SDR removes DC and global gain differences. The first-difference score emphasizes attacks and high frequencies. Leakage estimates the error component aligned with the rest of the mixture after projecting out the target. Smaller leakage is better. Scores do not correct for latency or compensate for song edits.

Use `note_metrics(reference, transcription)` with sample-timed MIDI dictionaries. It matches each onset to at most one same-pitch event within 50 ms, then reports F1, median absolute end-time error and exact program accuracy across the matches. Check near-equivalent programs and octave errors separately. Always audition quiet tails and overlapping sources.

On the original FluidSynth fixtures with TimGM6mb and four bars on CPU, HTDemucs had median SI-SDR of 14.90 dB for drums, 10.49 dB for bass and 11.23 dB for other. On the acoustic fixture, bass fell to −3.58 dB. This controlled comparison is sensitive to the bank and arrangement. It cannot rank models for finished songs.
