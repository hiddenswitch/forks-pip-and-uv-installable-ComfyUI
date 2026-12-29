# Beat This! beat tracking

Use the [offline API graph](../comfy/studio/workflows/beat_this.json) with a song named `folk.wav` in the input folder. It saves a mono click track aligned to the entire recording and the first four complete bars at the original sample rate. The song needs at least five detected downbeats. To extract the same bars from synchronized stems, reuse the grid and connect each stem to **Slice Audio by Beat or Bar**.

## Setup

The [Beat This! project](https://github.com/CPJKU/beat_this/tree/b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c) provides three final checkpoints. Its code is MIT licensed. Stage any one of the following variants and convert it before going offline. The converter checks the source SHA-256 before reading tensors.

```bash
variant=final0  # final0, final1 or final2
curl -fL "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/$variant.ckpt" -o "$variant.ckpt"
python -m comfy.studio.conversion.convert_stem_fission . "beat_this_$variant" --destination models/audio_encoders
```

**Find Beats and Downbeats** analyzes one recording at a time. It averages channels and resamples to 22.05 kHz. It evaluates frame probabilities at 50 Hz in overlapping windows. The JSON output uses zero-based sample positions in the original recording. BPM uses the median beat interval. Beats per bar uses the most frequent number of beats between downbeats. Neither summary describes tempo or meter changes. A zero value means the grid lacks enough events for that estimate. Inspect the accented clicks before cutting live or syncopated recordings. Slices start at the selected beat or downbeat (numbered from one) and stop just before the next requested boundary.

## Validation

On an RTX A5000 with an 82.04-second YuE2 folk recording, all three native models reproduced every reference beat and downbeat timestamp from the same mono input. Models final0 and final1 returned 115 beats and final2 returned 114. All three returned 30 downbeats, an estimated 85.71 BPM and four beats per bar. Agreement with the model implementation does not establish ground truth. The offline graph with final0 preserved the source samples exactly in the 533,760-sample stereo cut starting at sample 8,640 at 48 kHz.

## Offload check

On a 36.4 s 48 kHz recording, final0 produced the same 75 beat positions and downbeat grid on an RTX A5000 in normal, low VRAM and no VRAM modes. The first prediction including checkpoint load took 0.72–0.76 s in low and no VRAM modes. Warm predictions took 0.09–0.12 s. Peak allocated CUDA memory measured 158 MiB in normal and low VRAM modes and 81 MiB with no weights kept resident. A forced interruption followed by another prediction returned the identical grid in all three modes. Measurements exclude audio decoding and resampling.
