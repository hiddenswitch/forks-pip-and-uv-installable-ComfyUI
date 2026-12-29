# Hybrid Transformer Demucs

Use [the example API graph](../comfy/studio/workflows/htdemucs.json) with `input/song.wav`. The loader accepts converted weights in `models/audio_encoders` and uses ComfyUI's model manager for each network. Connect the collection to **Save Audio Stems**, **Select Audio Stem** or **Remix Audio Stem**.

Download the files for a variant from Meta's model directory using the exact filenames below. [Demucs](https://github.com/facebookresearch/demucs/tree/e976d93ecc3865e5757426930257e200846a520a) is MIT licensed.

| Variant | Files under https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/ | Estimates |
|---|---|---|
| htdemucs | 955717e8-8726e21a.th | drums, bass, other, vocals |
| htdemucs_ft | f7e0c4bc-ba3fe64a.th, d12395a8-e57c48e6.th, 92cfc3b6-ef3bcb9c.th, 04573f0d-f3cf25b2.th | one specialist per stem in the same order |
| htdemucs_6s | 5c90dfd2-34c22ccb.th | the base four plus guitar and piano |

Run once per variant with the files in the same directory. The converter checks SHA-256 before loading and needs no Demucs package.

```sh
python -m comfy.studio.conversion.convert_stem_fission /path/to/files htdemucs_ft
```

Selecting a single target in FT runs just that network. The other variants always compute their full output internally. Inference uses 7.8-second windows with 50% overlap at 44.1 kHz. Estimates are stereo at the input rate. Use the second output of **Select Audio Stem** for a backing track that sums with the isolated stem to the original.

All six converted networks matched the reference forward pass exactly on a 7.8-second stereo test at highest FP32 matmul precision on an A5000. The overlap-add stage adds floating-point rounding. Full songs can differ from the Demucs CLI, which also supports random shifts and different windowing.
