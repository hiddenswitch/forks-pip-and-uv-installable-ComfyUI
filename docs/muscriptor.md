# MuScriptor Large

For a full mix, use the [offline graph](../comfy/studio/workflows/muscriptor.json) to generate a multitrack Standard MIDI File. For an isolated melodic part where velocity and pitch bends matter, try [Basic Pitch](basic_pitch.md).

Stage the [Large checkpoint](https://huggingface.co/MuScriptor/muscriptor-large/tree/8809fdfbed2affa7ade94a7059e746e3880720e7) as `models/audio_encoders/muscriptor_large.safetensors`. The model is CC BY-NC 4.0. Verify the 5,465,642,136-byte file before loading it. The [reference code](https://github.com/muscriptor/muscriptor/tree/2d8f3289cd65b743fb2aee9ce78131214a744ca4) is MIT licensed. No tokenizer files or Python model packages are needed at inference.

```bash
echo 'ac4eb6ea87dfc26b6ca6b954c6b967ab87ad4c7d08e078b25214f13ed051f397  models/audio_encoders/muscriptor_large.safetensors' | sha256sum -c -
```

Load a single recording as `song.wav`. Set the tempo manually or connect a BPM estimate from [Beat This!](beat_this.md). The node emits MIDI and JSON. The model analyzes the channel mean at 16 kHz and uses five-second windows. Notes held at the boundary are fed into the next window. The audio encoder and token decoder are managed separately. The current mode uses greedy decoding with a maximum of 2,000 tokens per window. Dense passages can reach that limit. The 10 ms time grid is converted back to source sample positions. The tempo sets the export clock and never changes the performance timing.

**Save MIDI** creates a tempo track and one track per detected program. Percussion uses channel 10. The model predicts note on/off states, so this workflow uses velocity 100 without pitch bends. Program numbers are zero-based. Review the instrument assignments and any open notes at the end before production use.

On a 13-second excerpt of Kevin MacLeod's *Vibe Ace*, all 605 non-EOS tokens across three windows matched the reference on an RTX A5000 with the same 16 kHz input. The offline graph's MIDI file decoded independently to 169 notes with a 13-second duration. Its parts comprised 7 notes on program 2, 61 on program 33, 39 on program 88 and 62 percussion hits. This confirms agreement on one clip. It does not rate the accuracy of the instrument labels.
