# MIDI playback and editing

Put trusted SF2 or SF3 banks in `models/soundfonts`. Run `comfyui models download known://soundfonts/TimGM6mb.sf2` for the example bank. The built-in sample player writes stereo float samples directly without opening a playback device.

[Render a lead and a transcribed band](../comfy/studio/workflows/music_render.json) takes `input/lead.mid`, `input/heartmula.wav`, TimGM6mb.sf2 and MuScriptor Large. Remove nodes 4–9 for file playback alone. The local test rendered 47 imported notes and 506 transcribed notes across programs 24, 26, 33, 52 and drums. Both WAVs contain 1843200 frames at 48 kHz including a two-second release tail.

Use synchronous type 0 or 1 files with quarter-note timing and up to 16 ports. Direct MIDI links retain the original file for re-export and playback, including tempo changes, pitch wheels and controllers. The pitch bend switch applies to new single-program note scores. Playback ignores SysEx and text. The selected bank determines available instruments. The built-in player supports sample loops, volume envelopes, pitch bend, pan, expression and sustain. It omits custom modulators, chorus, reverb and aftertouch. Instruments using those features can sound different in a DAW.

For note edits, send the JSON output to Edit MIDI Score (JSON). Note times already include tempo changes. This route reduces the performance to notes and programs at the initial tempo and discards continuous controls. Use the original MIDI connection for faithful replay. Render at most an hour per pass.
