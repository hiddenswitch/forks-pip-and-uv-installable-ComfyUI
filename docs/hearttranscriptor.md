# Offline sung lyrics

Stage [HeartTranscriptor-oss](https://huggingface.co/HeartMuLa/HeartTranscriptor-oss/tree/938790159503acdc0d13f040fa38df84bb7d0d91) locally. The [heartlib](https://github.com/HeartMuLa/heartlib) code uses Apache 2.0. See the checkpoint card for weight terms. Run the following command from your ComfyUI base directory.

```bash
python -m comfy.studio.conversion.convert_hearttranscriptor HeartTranscriptor-oss
```

The converter verifies the weights, tokenizer and generation settings and writes a single FP32 file under `models/audio_encoders`. Put a song in `input/heartmula.wav` or edit the LoadAudio input in the [API graph](../comfy/studio/workflows/hearttranscriptor.json). Set the language to a Whisper language code or use `auto` for detection on the first non-silent window.

Transcribe Lyrics returns TIMED_LYRICS, plain text, LRC and JSON. The example saves JSON and LRC-formatted text. Segment and word positions use the original sample rate. The decoder runs greedily on independent 30-second mono windows at 16 kHz. When the model omits an end timestamp, `window_end` is true and the segment ends at the window boundary. LRC then often has only one line per window.

Word onsets use dynamic time warping on six decoder attention heads at 20 ms resolution. Ends are the next onset or window boundary. Simultaneous estimates can give a zero duration. Unspaced scripts may use character groups. Review repeated lines, instrumental passages, language changes and words crossing a window boundary before editing vocals.

On an RTX A5000, FP32 English decoding of the first 30 seconds of the HeartMuLa, ACE Flash and MiniMax Music 3 examples reproduced all 86 Transformers token IDs and timestamp positions. The model misheard several words in the MiniMax opening and added words before the ACE verse. Test on isolated vocals as well as the full mix.
