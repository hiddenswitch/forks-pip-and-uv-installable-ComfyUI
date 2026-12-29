# Twelve-instrument separation with DeFormer

Use [this API graph](../comfy/studio/workflows/deformer.json) with `song.wav` in the input directory.
It saves twelve time-aligned float WAV files and a mix without keys. The
existing Select Audio Stem, Remix Audio Stem and Save Audio Stems nodes also
work on these tracks. Choose one target on Load DeFormer to skip the other
eleven final decoder passes. All twelve sources still participate in attention.

The outputs are drums, bass, vocals, piano, acoustic guitar (`ac_guitar`),
electric guitar (`e_guitar`), wind, pitched percussion (`pitched_perc`), keys,
sitar, sound effects (`sfx`) and strings. The model estimates each independently
at its output. They may contain leakage and need not sum exactly to the mix.
The second Select Audio Stem output always subtracts the estimate from the
original. For a conventional four-way split see [Stem Fission](stem_fission.md).

## Prepare weights

The [Meta release](https://huggingface.co/facebook/DeFormer/tree/5e8783ca563f997dc697bc10c0241a1e42d63ee7)
lists CC BY-NC 4.0. Run the converter from the checkout with the fork installed.
Substitute any variant in the table below. Copy the verified conversion from
`models/audio_encoders` to the corresponding offline model directory.

```sh
hf download facebook/DeFormer deformer_m.pt --revision 5e8783ca563f997dc697bc10c0241a1e42d63ee7 --local-dir weights
python -m comfy.studio.conversion.convert_stem_fission weights deformer_m
```

## Local measurements

One RTX A5000, five seconds of 44.1 kHz stereo music, two overlapping
four-second windows, twelve outputs. Times include the device load after
opening the converted file. Peaks are allocated PyTorch GPU memory.

| Variant | Default time | Default peak | Low memory peak |
|---|---:|---:|---:|
| deformer_s | 6.1 s | 10.7 GiB | 6.6 GiB |
| deformer_m | 13.5 s | 16.3 GiB | 10.2 GiB |
| deformer_paper | 5.0 s | 6.3 GiB | 4.1 GiB |
| deformer_paper_adv | 4.7 s | 6.3 GiB | 4.1 GiB |

The default uses BF16 autocast on supported CUDA devices and FP32 elsewhere.
All 48 tracks matched [Meta's code](https://github.com/facebookresearch/DeFormer/tree/479901744958475bca09d0c1e52ae088752fb056)
sample for sample under PyTorch inference mode, with decoder fusion run one
instrument at a time in both implementations to fit GPU memory. PyTorch
no-grad mode alone can produce different values. Low memory subdivides
independent attention and MLP batches, which changes rounding. Float32
disables BF16 autocast and may need more memory. The timing comparison
does not rank the variants by listening quality.
