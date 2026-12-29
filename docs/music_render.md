# MIDI playback and editing

Stage `mido==1.3.3` in the ComfyUI environment and install the FluidSynth 2 shared library before going offline. On Ubuntu 24.04 the runtime package is `libfluidsynth3`. Put trusted SF2 or SF3 banks in `models/soundfonts`. The synthesizer writes stereo float samples directly without opening a playback device.

[Render a lead and a transcribed band](music_render.json) takes `input/lead.mid`, `input/heartmula.wav`, TimGM6mb.sf2 and MuScriptor Large. Remove nodes 4–9 for file playback alone. The local test rendered 47 imported notes and 506 transcribed notes across programs 24, 26, 33, 52 and drums. Both WAVs contain 1843200 frames at 48 kHz including a two-second release tail. Peaks were 0.064 and 0.381 at gain 0.35.

Use synchronous type 0 or 1 files with quarter-note timing and up to 16 ports. Direct MIDI links retain the original file for re-export and playback, including tempo changes, pitch wheels and controllers. The pitch bend switch applies to new single-program note scores. Playback ignores SysEx and text. The selected bank determines available instruments. Timing precision is limited by FluidSynth’s internal synthesis block.

For note edits, send the JSON output to Edit MIDI Score (JSON). Note times already include tempo changes. This route reduces the performance to notes and programs at the initial tempo and discards continuous controls. Use the original MIDI connection for faithful replay. Render at most an hour per pass.
