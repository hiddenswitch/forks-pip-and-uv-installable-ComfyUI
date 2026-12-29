# Offline Music Studio

Choose **Audio → Music Studio** in the blueprint browser. Open the group to edit the signal chain. The matching prompts below run through the standard API or embedded client with custom nodes disabled. All model inference is local. The examples write into the configured output directory.

## Prepare a workstation

1. Install the fork and its matched dependencies. Stage the checkpoints from the guides below before disconnecting. Keep models in their normal ComfyUI folders. Local conversion tools take downloaded weights and produce native safetensors. They do not run inside the graph.
2. [manifest.json](manifest.json) lists every graph, node class, example input, runtime dependency, model path, file size and digest. All 19 examples together use 20 checkpoint files, about 102.3 GiB. The hashes identify the exact files used in qualification. Locally converted equivalents may have different metadata or tensor ordering. Verify their provenance separately.
3. Run `python tools/check_music_studio.py 3 5 --models /path/to/models --inputs /path/to/input` from a source checkout. Replace the numbers or omit them to check the entire collection. Omit `--inputs` for weights only. Use `--size-only` for inventory without integrity verification.
4. Point Load Audio and Load Video at your own media. The examples use a 36.4 s reference song named `heartmula.wav`, a second take named `ace_flash.wav`, aligned `vocals.wav` and `instrumental.wav`, a damaged `compressed.wav` and a short constant-rate `cues.mp4`. Keep the audio and reference score paired in workflow 11. The test clips are separate from the source distribution.
5. For time stretching, install the Rubber Band 3 shared library. For [SoundFont playback](../music_render.md), stage FluidSynth 2, mido and a trusted bank. The MIDI exporters require neither synthesizer nor bank.

## Editor and API workflows

| Prompt | Models and controls |
|---|---|
| [01 Song from a brief](01%20Song%20from%20a%20brief.json) | [MOSS Music](../moss_music.md) drafts lyrics. [HeartMuLa and HeartCodec](../heartmula.md) sing them. Edit the brief and genre tags together. Check the ending against the duration cap. |
| [02 Two vocal takes](02%20Two%20vocal%20takes.json) | [ACE Music Flash](../music_generation.md) samples two seeds. Keep both lyric widgets synchronized. |
| [03 Four synchronized stems](03%20Four%20synchronized%20stems.json) | [Stem Fission Large](../stem_fission.md) separates drums, bass, vocals and residual music. |
| [04 Twelve stems and MIDI](04%20Twelve%20stems%20and%20MIDI.json) | [DeFormer](../deformer.md) and [Basic Pitch](../basic_pitch.md) export separate tracks. Review pitched events on drums and effects before reuse. |
| [05 Instrumental and dry vocal](05%20Instrumental%20and%20dry%20vocal.json) | Stem Fission Large, complementary backing and a second dereverberation pass. |
| [06 Change lyrics](06%20Change%20lyrics.json) | [ACE-Step XL](../ace_step_edit.md) cover-nofsq, re-separation and the original backing. Review phrasing, repetitions and melodic drift. |
| [07 Change genre](07%20Change%20genre.json) | ACE-Step XL cover with the original vocal routed over the generated instrumental. Audition the raw cover and remix separately. |
| [08 Extend an outro](08%20Extend%20an%20outro.json) | ACE-Step XL and waveform punch-in. The example adds six seconds with a 40 ms crossfade. |
| [09 Add vocals](09%20Add%20vocals.json) | ACE-Step XL lego over an instrumental. Match the edit end to the recording duration. |
| [10 Back a vocal](10%20Back%20a%20vocal.json) | [Magenta RealTime 3](../magenta_rt3.md) generates bass, drums and other backing from an isolated vocal. |
| [11 Sing a MIDI phrase](11%20Sing%20a%20MIDI%20phrase.json) | [SoulX-Singer](../soulx_score.md) uses a reference score and monophonic MIDI. Match one phonetic syllable per target note. |
| [12 Add a drum track](12%20Add%20a%20drum%20track.json) | Magenta RealTime 3. Change the role or substitute your own offline style tokens. |
| [13 Beat matched mashup](13%20Beat%20matched%20mashup.json) | [Beat This!](../beat_this.md), Stem Fission and [beat mapping](../music_warp.md). Match keys by relative major or disable transposition. |
| [14 Analyze and transcribe](14%20Analyze%20and%20transcribe.json) | Beat grid, triads, recurring phrases, [HeartTranscriptor](../hearttranscriptor.md) lyrics and a separate MOSS interpretation. Prefer the grid for timing. |
| [15 Tempo locked loop](15%20Tempo%20locked%20loop.json) | [Stable Audio 3](../stable_audio_3.md), Beat This! and Rubber Band. Eight beats at 120 BPM make a four-second loop. |
| [16 Sound effect](16%20Sound%20effect.json) | [MOSS SoundEffect v2](../moss_sfx.md) generates a five-second one-shot. |
| [17 Restore and master](17%20Restore%20and%20master.json) | [Apollo](../apollo.md) and [SonicMaster](../sonicmaster.md) blend with dry audio before loudness control. Compare at matched loudness. |
| [18 Score a video](18%20Score%20a%20video.json) | Stable Audio 3 and MOSS SoundEffect with [frame cues](../music_video.md). Keep WAV stems for final conform. |
| [19 Song to multitrack master](19%20Song%20to%20multitrack%20master.json) | HeartMuLa → Stem Fission → [timeline](../studio_mix.md) with vocal gain automation, stems, premaster and master. |

## Other model choices

* For lyric-driven alternatives compare [MiniMax Music 3](../minimax_music3.json), [YuE2](../yue2_folk.json), [SheetSage2 melody conditioning](../yue2_cover.json) and [MuLaCover](../mulacover.json). ACE-Step also supports repaint, extraction, insertion, prepending and completion. See [generation settings](../music_generation.md).
* For guided extraction use [SAM Audio](../sam_audio.md). For lead and backing vocal passes try [RoFormer](../roformer.md). [HTDemucs](../htdemucs.md) includes a four-model ensemble and a six-source option.
* For multi-instrument transcription choose [MuScriptor](../muscriptor.md). For vocal intonation and harmonies use [RMVPE](../vocal_pitch.md), [ROSVOT](../rosvot.md) and [SoulX-Singer SVC](../soulx_svc.md). [Seed-VC and YingMusic-SVC](../singer_transfer.md) take reusable reference conditioning.
* [Songwriting](../songwriting.md) combines descriptive references and drafts, translates or revises lyrics locally. [Multitrack mixing](../studio_mix.md) covers automation, inserts, ducking, metering and alternate renders.

## Choose a production preset

These are starting settings for the nodes in the examples. Maximum Quality is the default in workflows 03 and 19. For each setting, compare the result against a level-matched bypass and check the tails of isolated tracks.

| Preset | Separation | When to use it |
|---|---|---|
| Maximum Quality | Stem Fission Large, highest | Final exports. For ACE-Step Base or XL Base edits start at 60 steps, CFG 3, then use an explicit waveform transition. |
| Balanced | Stem Fission Small, medium | Auditioning edits. For difficult bass parts try Large at medium before increasing overlap. |
| Low VRAM | HTDemucs four-source | Draft splits on GPU or CPU. Use one model at a time. Start with short cues and save intermediates between graphs. |

On the [four-bar evaluation fixtures](../music_evaluation.md) the three separator configurations above peaked at 5,262, 2,971 and 489 MiB of allocated CUDA memory respectively on an RTX A5000. The highest setting improved median SI-SDR over Large at medium by 1.7 dB for drums, 0.3 dB for bass and 1.0 dB for other parts. It took about four times as long. The fixtures have no vocals. Longer inputs and sequential model changes can need substantially more memory. The full generation and mastering graph used a 24 GiB card.

For alignment, check the downbeat and meter before using a grid. Beat This found the intended pulse on the fixtures but sometimes inferred two beats per bar for a four-beat arrangement. Review swing and drum events particularly carefully before committing MIDI. MuScriptor matched most notes on the pop example and missed most on the swing fixture.

## Production limits

Use floating-point WAV through editing. The dry mix can exceed unity. Check true peak after limiting and again after delivery encoding. Calibration used dual RTX A5000 cards, with each embedded process restricted to one card, 36 GiB host memory and no swap. Timings under concurrent jobs are workload specific. Select highest separation quality for final renders, keep original-rate audio, and compare seeds at matched loudness. For previews reduce overlap, select fewer heads or shorten the cue. Low VRAM support varies by layer and device.

Generated lyrics can repeat, miss words or end at a duration limit. Transcription and semantic section descriptions can invent text. Estimated triads and a global key cannot guarantee compatible progressions. Singing references require permission and accurate alignment. Model guides describe checkpoint terms and qualification limits. Listen to the delivered takes before using a preset for a production.
