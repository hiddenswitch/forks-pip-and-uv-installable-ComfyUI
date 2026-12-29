# HeartMuLa 3B and HeartCodec

The [offline graph](../comfy/studio/workflows/heartmula.json) uses the Happy New Year 3B model to turn lyrics and style tags into eight audio codebooks at 12.5 frames per second. HeartCodec reconstructs stereo audio at 48 kHz. The generator, prompt embeddings, flow network and waveform decoder are managed by ComfyUI. The generator and codec each have a seed, so a cached song can be decoded again without regenerating its notes.

## Preparation

Stage the [Happy New Year model](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year/tree/0fb70412833981ee706a7254c18c538f9b2dc150), [HeartMuLaGen tokenizer](https://huggingface.co/HeartMuLa/HeartMuLaGen/tree/1f9ce19c1b55ccbee30eb6f964ed799c299837ba) and [January 2026 HeartCodec decoder](https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123/tree/58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f) locally. Use the original shard names. The [heartlib reference implementation](https://github.com/HeartMuLa/heartlib/tree/4406d1edaddbc0e0adcc94c1206e49c355be6f75) is Apache 2.0. See each model card for the weights.

Run from your ComfyUI base directory. Replace the three input paths below with the staged directories. Conversion verifies SHA-256 digests, embeds the tokenizer and folds waveform decoder weight normalization. Allow approximately 22 GB of additional disk space for the two converted files in `models/audio_encoders`.

```bash
python -m comfy.studio.conversion.convert_heartcodec HeartCodec-oss-20260123
python -m comfy.studio.conversion.convert_heartcodec HeartMuLa-oss-3B-happy-new-year --tokenizer HeartMuLaGen/tokenizer.json
```

## Generation

Provide comma-separated style tags and sectioned lyrics. Start with guidance 1.5, top-k 50 and temperature 1. The duration is a ceiling. The combined text prompt and generated frames must fit 8,192 positions. HeartCodec uses 29.76-second windows with 4.16 seconds of shared context and a linear crossfade. Start with 10 flow steps and guidance 1.25.

The offline graph generated 36.4 seconds of stereo audio from four lyric lines on an RTX A5000 with a 48-second ceiling. The sample peak was 0.962. A separate full-precision comparison against the reference generator with seed 42 matched all 160 code indices in the first 20 frames. The reference cache was limited to 1,024 positions to fit the GPU. This short comparison does not establish whole-song determinism.

## Score-guided covers

[MuLaCover API graph](../comfy/studio/workflows/mulacover.json) sends an editable, eight-second score to the generator and saves the MIDI guide alongside the stereo result. Stage [MuLaCover](https://huggingface.co/HeartMuLa/MuLaCover/tree/0f36fb401ac0c7f40412d7b423fc4dc2684d6cf3), [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) and the HeartCodec decoder above. MuLaCover uses [separate source, checkpoint and output terms](https://github.com/HeartMuLa/MuLaCover/blob/adc31cf7434ae0e8e3f0a221fd30500fd6853ffe/LICENSING.md), including CC BY-NC 4.0 for the weights.

```bash
python -m comfy.studio.conversion.convert_heartcodec MuLaCover --style Qwen3-Embedding-0.6B
```

Allow 40 GB free during conversion for the temporary mapped tensors and final FP32 checkpoint. The resulting file contains both tokenizers and the style encoder. The encoder, prompt embeddings, generator, flow and waveform decoder load independently.

Connect MIDI from Basic Pitch, MuScriptor or MidiFromJson. Choose distinct programs for the melody, harmony and drums. Use -1 to omit an input. Program 128 denotes drums. The graph uses programs 0, 1 and 128 respectively. Note times are integer samples at the score's sample rate. The model receives sixteenth-note onset and sustain states, chord pitch classes and drum hits. Set the score tempo before generation. A guide conditions the performance without constraining the output length. The graph accepts text style and lyrics, with no reference-audio timbre embedding.

On an RTX A5000 the graph reached its 24-second limit with a sample peak of 0.718. In a separate FP32 run with seed 42, all 80 indices across the first ten frames matched the [reference](https://github.com/HeartMuLa/MuLaCover/tree/adc31cf7434ae0e8e3f0a221fd30500fd6853ffe). The largest first-frame logit difference was 0.0000091. The reference used a 1,024-position backbone cache. This comparison covers the opening only.
