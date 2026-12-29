# Magenta RealTime 3 accompaniment

The [offline API workflow](magenta_rt3.json) generates bass and drums alongside `input/heartmula.wav`. Substitute a recording with room for the requested instruments. The graph saves a separate float WAV and an equal-weight preview. Choose bass, drums, other instruments or any combination. The model improvises and may duplicate parts already present in the source.

## Setup

Stage [Google's weights](https://huggingface.co/google/magenta-realtime-3/tree/d432ee581d834114ee99e1b11cca1b1d91f5b61b) with the original directory layout. The converter needs `checkpoints/mrt3_base.safetensors` and `resources/spectrostream/encoder.safetensors`. Run from the fork root.

```bash
PYTHONPATH=. python tools/convert_magenta_rt.py magenta-realtime-3
```

The converter checks both file hashes and writes a single 8.9 GiB FP32 checkpoint to `models/audio_encoders`. Load Magenta RealTime 3 registers separate SpectroStream encoder, Depthformer and decoder models with ComfyUI. All state is local to a render. Input is mono or stereo. Generation uses 48 kHz stereo frames of 40 ms, flushes two frames of lookahead and returns to the original sample rate and length. The decoder uses the reference gain of 0.5. No additional peak normalization is applied.

## Style

Leave style tokens empty for audio and role conditioning alone. To prepare a text style locally, also stage `resources/musiccoca` and install `ai-edge-litert` and `sentencepiece` in the conversion environment. The optional preparation tool uses Google's CPU LiteRT text encoder and quantizer. Paste the resulting comma-separated numbers into the graph. Inference only needs the converted model and the numbers.

```bash
PYTHONPATH=. python tools/magenta_style.py magenta-realtime-3/resources/musiccoca 'jazz pop, brushed drums, walking upright bass'
```

Use up to twelve levels, masking individual levels with -1. Start with temperature 1 and top-k 30. Top-k 1 selects the strongest token at each level. Seeded draws use a private generator. The example uses the reference mirror conditioning with unconditioned role and style in the second row.

## Qualification and attribution

The architecture and conversion mapping adapt the [Apache-2.0 PyTorch port](https://huggingface.co/magenta-community/magenta-realtime-3/tree/1261f15eb4b46d3caaa0a384491c6166d1d10126/mrt3_torch) of [Google Magenta RealTime 3](https://github.com/magenta/magenta-realtime). The original weights use CC BY 4.0.

On an RTX A5000 with FP32 matmul precision set to highest, a 20-frame greedy test matched all 228 output codes and a 100-frame seed-42 drum test matched all 1,188 codes. Both waveforms matched exactly over the emitted interval after removing the reference stream's 80 ms startup delay. The second test took 10.14 seconds for four seconds of input on a warm model. This implementation targets offline production. The 36.4-second embedded graph produced 1,747,200 samples per channel with a sample peak of 0.998. Reduce mix gain when summing tracks.
