# Extract a sound by description

[Example API graph](../comfy/studio/workflows/sam_audio.json) takes `input/sam-mixture.wav`, isolates a speaking person, and writes the estimate, the predicted background and the original minus the estimate. The graph uses four-second windows to exercise transitions. For production, start with the 20-second default.

## Prepare weights

Download `checkpoint.pt` and its license from one of the pinned Meta repositories, and `model.safetensors` plus `tokenizer.json` from [Google T5 Base](https://huggingface.co/google-t5/t5-base/tree/a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1). Keep the two source directories separate. The Meta models use the [SAM License](https://github.com/facebookresearch/sam-audio/blob/bb4c6999d2677c7402360e426afc01ddfad6dce0/LICENSE).

| Variant | Transformer |
|---|---|
| [sam-audio-large](https://huggingface.co/facebook/sam-audio-large/tree/5f2cd3a9471a08c7282c06036be6893e18de8b70) | 22 blocks, width 2816 |
| [sam-audio-base](https://huggingface.co/facebook/sam-audio-base/tree/81f64008f9f957c2b57a45923fb5299c66e9d186) | 16 blocks, width 2048 |
| [sam-audio-small](https://huggingface.co/facebook/sam-audio-small/tree/20b65f56888142eebe7c37448c6f6b3b32600e9b) | 12 blocks, width 1536 |

Run from the fork checkout, substituting your variant name.

```sh
python -m comfy.studio.conversion.convert_stem_fission /path/to/sam-audio-large sam-audio-large --t5 /path/to/t5-base
```

Conversion checks all three SHA-256 digests and writes a self-contained safetensors file under `models/audio_encoders`. It retains the text encoder, DACVAE including its watermark path, and the conditional flow transformer. The three modules are managed independently. The text-only pipeline omits the vision model, automatic span prediction and candidate ranking. No source repository or Hugging Face access is needed at inference time.

## Using the nodes

Connect **Load SAM Audio** and an audio source to **Extract Sound by Description (SAM Audio)**. Describe a sound such as “a hand clapping”. Optional time hints use one interval per line in seconds. A positive hint marks presence and a negative hint marks absence. In overlapping intervals the last line wins. Hints guide generation and do not hard-mute the output.

```text
+ 2.5 3.5
- 6 8
```

The target and the predicted residual are separate mono estimates at the input sample rate. The model listens to the channel average. Sounds that cancel in mono may be missed. Mix minus target preserves the original channel count and is the complementary signal for remixing. For longer recordings, the node uses overlapping windows with shared noise at matching times. The seed controls both sampling and the codec's message. Shorten the window to reduce activation memory.

On a six-second music and speech mixture, the Large model used the prompt “a person speaking”, seed 42, 16 midpoint steps and no time hints. On an RTX A5000 the native output had 98.52 dB signal-to-error ratio against the [reference pipeline components](https://github.com/facebookresearch/sam-audio/tree/bb4c6999d2677c7402360e426afc01ddfad6dce0/sam_audio/model) at highest FP32 matmul precision and 43.31 dB at accelerated precision. Speech SNR against the isolated speech improved from 1.70 to 12.65 dB in both runs. This comparison does not measure singing separation.

With the same prompt, settings and mixture, Base reached 11.78 dB speech SNR and Small fell to −1.49 dB. Their native outputs matched the reference at 99.58 and 100.92 dB signal-to-error ratio respectively at highest FP32 precision. Prefer Large for this example. Base is a useful smaller alternative. The separate time-hinted Large graph split this mixture into four-second windows. Adding the target to the complementary output reconstructed the input within 1.5 × 10⁻⁸ absolute error after float WAV export.
