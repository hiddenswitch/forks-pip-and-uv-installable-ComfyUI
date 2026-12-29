# HeartMuLa 3B and HeartCodec

The [offline graph](heartmula.json) uses the Happy New Year 3B model to turn lyrics and style tags into eight audio codebooks at 12.5 frames per second. HeartCodec reconstructs stereo audio at 48 kHz. The generator, prompt embeddings, flow network and waveform decoder are managed by ComfyUI. The generator and codec each have a seed, so a cached song can be decoded again without regenerating its notes.

## Preparation

Stage the [Happy New Year model](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year/tree/0fb70412833981ee706a7254c18c538f9b2dc150), [HeartMuLaGen tokenizer](https://huggingface.co/HeartMuLa/HeartMuLaGen/tree/1f9ce19c1b55ccbee30eb6f964ed799c299837ba) and [January 2026 HeartCodec decoder](https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123/tree/58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f) locally. Use the original shard names. The [heartlib reference implementation](https://github.com/HeartMuLa/heartlib/tree/4406d1edaddbc0e0adcc94c1206e49c355be6f75) is Apache 2.0. See each model card for the weights.

Run from the fork root. Replace the three input paths below with the staged directories. Conversion verifies SHA-256 digests, embeds the tokenizer and folds waveform decoder weight normalization. Allow approximately 22 GB of additional disk space for the two converted files in `models/audio_encoders`.

```bash
PYTHONPATH=. python tools/convert_heartcodec.py HeartCodec-oss-20260123
PYTHONPATH=. python tools/convert_heartcodec.py HeartMuLa-oss-3B-happy-new-year --tokenizer HeartMuLaGen/tokenizer.json
```

## Generation

Provide comma-separated style tags and sectioned lyrics. Start with guidance 1.5, top-k 50 and temperature 1. The duration is a ceiling. The combined text prompt and generated frames must fit 8,192 positions. HeartCodec uses 29.76-second windows with 4.16 seconds of shared context and a linear crossfade. Start with 10 flow steps and guidance 1.25.

The offline graph generated 36.4 seconds of stereo audio from four lyric lines on an RTX A5000 with a 48-second ceiling. The sample peak was 0.962. A separate full-precision comparison against the reference generator with seed 42 matched all 160 code indices in the first 20 frames. The reference cache was limited to 1,024 positions to fit the GPU. This short comparison does not establish whole-song determinism.
