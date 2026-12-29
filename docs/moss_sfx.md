# Offline sound effects

Stage [MOSS SoundEffect v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/tree/517659da401f2702565ddafda9379efc7ccfc6ab) (Apache 2.0). From your ComfyUI base directory run
`python -m comfy.studio.conversion.convert_moss_sfx /path/to/snapshot`. The converter checks source hashes and writes about 12 GiB to `models/audio_encoders/moss_sfx_v2.safetensors`. Keep the filename or include `moss_sfx` in it. No repository Python executes at inference.

Queue [the example](../comfy/studio/workflows/moss_sfx.json) for a 48 kHz mono float WAV. The Qwen3 encoder, Wan transformer and DAC decoder use separate ComfyUI model patchers. Duration conditions the prompt and crops a full 30 s generation, so a short clip still costs a full pass. Leave room for tails or fade before looping. Guidance 1 skips the negative pass.

On an RTX A5000 the example seed 42 at 100 steps took 81 s with highest FP32 matmul precision and used 14.72 GB peak allocated CUDA memory. Compared with the upstream implementation at 6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0 using PyTorch SDPA and disabling its forced BF16 autocast, the first positive prediction matched at 128 dB SNR and the five-second waveform at 68.2 dB. Default accelerated graph execution matched that FP32 waveform at 26.0 dB. BF16 autocast produced a distinct take. These measure numerical agreement only.
