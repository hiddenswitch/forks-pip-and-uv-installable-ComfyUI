# Singing transcription

Use the [ROSVOT graph](rosvot.json) for a monophonic lead vocal. Place a dry recording in `input/vocals.wav` or connect the vocals output of a separator to Singing to MIDI. The graph writes a MIDI file, a score with sample-based times and an array of estimated word boundaries. Set BPM for export. The detected note times stay fixed.

Obtain the checkpoints linked by [ROSVOT](https://github.com/RickyL-2000/ROSVOT) or the [SoulX preprocessing bundle](https://huggingface.co/Soul-AILab/SoulX-Singer-Preprocess/tree/83dc50289d22a81b1e9998f5b9e111aef7c1fdcd/rosvot). The three weight files are byte-identical in both sources. The original ROSVOT code uses MIT terms. The SoulX project uses Apache 2.0. Review model cards for checkpoint terms.

Install librosa in the conversion environment to reproduce the mel filters. Supply the parent folder containing `rmvpe/model.pt`, `rwbd/model.pt` and `rosvot/model.pt`. This RMVPE differs from the standalone vocal pitch checkpoint.

```bash
PYTHONPATH=. python tools/convert_rosvot.py checkpoints
```

Conversion pins all three hashes, loads tensors only, and drops unused training layers. Inference uses three managed models. The analysis rate is 24 kHz with a 128-sample hop. Windows over 4,000 frames use 3,200-frame centers with up to 400 context frames on each side. Check sustained notes near window joins.

On an RTX A5000, a 16-second FP32 comparison matched all 27 note boundaries, both word boundaries and all 28 pitch labels including a rest. The [reference wrapper](https://github.com/Soul-AILab/SoulX-Singer/blob/e7cb72478bfd7fa67156db53bfc9a691cfcab314/preprocess/tools/note_transcription/model.py) needed one local correction to read word predictions from the RWBD result. Model code and weights were unchanged. The full 36.4-second embedded example yielded 47 notes but only nine word boundaries. The Mandarin-trained word model can miss English syllables. Use HeartTranscriptor for lyric text and review timing by ear.
