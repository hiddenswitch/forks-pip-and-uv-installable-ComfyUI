# Score a video offline

[Queue the cue sheet](music_video.json) with a 10 s constant-rate clip named `cues.mp4`, Stable Audio 3 Medium, T5Gemma and MOSS SoundEffect v2. The graph scores the picture, places a generated door sound at frame 90, exports a float stereo score, effects track and master, then makes an H.264 preview. The new track replaces the original audio. Route Get Video Components audio to a separate clip to retain dialogue.

Video Soundtrack Cue returns generation length with an optional extra tail, the first sample, the number of samples to keep and the total timeline duration in samples. Use the same sample rate throughout the project. Start and end are zero-based, with the end excluded. Zero end uses the rest of the video. Use seconds for variable-rate sources. For long videos, score overlapping cues within the model duration limit. Omit nodes 20–22 to avoid decoding and re-encoding all images when only sound is needed.

Verified on 300 frames at 30000/1001 fps. All three audio files have 480480 frames at 48 kHz. The first nonzero effects sample is 144144. The generated sound’s transient can occur after its start, so trim the attack to taste. The MP4 preview retained all frames and encoded 10.010 s of AAC. The encoder rounded the picture rate to 29.97 fps, giving 10.010010 s of video. Use the WAV master for final conform.
