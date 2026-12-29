# Stem Fission

Use **Load Stem Fission** and **Separate Audio (Stem Fission)** with a local
mono or stereo recording. The model processes overlapping eight-second windows
and returns stereo at the original sample rate and length. Mono is duplicated.
The encoder and selected heads use ComfyUI model patchers on one device.
The mix and finished tracks live in host memory.

## Prepare weights once

From the checkout root with the fork installed, download the
[original weights](https://huggingface.co/facebook/stem-fission/tree/ae009a93ae9a4eeecc05568b55ce9f13056ca335)
and convert the variants you need. The converter checks the SHA-256 of each
source file before loading its tensors. Copy the resulting safetensors files
to the offline machine's configured `models/audio_encoders` directory.
No download runs during graph execution.

```sh
hf download facebook/stem-fission --revision ae009a93ae9a4eeecc05568b55ce9f13056ca335 --include '*.pt' --local-dir weights
python -m comfy.studio.conversion.convert_stem_fission weights v1-Large
python -m comfy.studio.conversion.convert_stem_fission weights v1-Small
python -m comfy.studio.conversion.convert_stem_fission weights dereverb-v1-Large
```

| Variant | Outputs | Default quality |
|---|---|---|
| v1-Large | vocals, drums, bass and residual other | highest |
| v1-Small | four directly estimated tracks | medium |
| dereverb-v1-Large | dry vocals and residual reverb from a vocal track | highest |

For just vocals, choose **vocals** in the Large loader to skip the drum
and bass heads. **other** requires all three heads. Highest quality uses
four overlapping windows per interior sample. Large also refines its
estimates over three passes at high and highest quality.

## Example API prompt

Place `song.wav` in the input directory. This graph saves every track as
32-bit float WAV and a separate karaoke mix.

```json
{
  "1": {"class_type":"LoadAudio","inputs":{"audio":"song.wav"}},
  "2": {"class_type":"StemFissionLoader","inputs":{"model_name":"stem-fission-v1-Large.safetensors","quality":"highest","target":"all"}},
  "3": {"class_type":"StemFissionSeparate","inputs":{"model":["2",0],"audio":["1",0]}},
  "4": {"class_type":"SaveAudioStems","inputs":{"stems":["3",0],"filename_prefix":"audio/song","format":"wav"}},
  "5": {"class_type":"SelectAudioStem","inputs":{"stems":["3",0],"stem":"vocals"}},
  "6": {"class_type":"SaveAudioAdvanced","inputs":{"audio":["5",1],"filename_prefix":"audio/karaoke","format":"wav"}}
}
```

**Select Audio Stem** returns the isolated track and the original minus that
track. Small's estimates can leave a residual when summed. **Remix Audio Stem**
applies only the change to the original, preserving that residual. Chain the
stems output for further edits. Supply a full-length aligned replacement to
punch in a section, choose the start and end in seconds and set the fade in
milliseconds. The fades lie inside the region. Set gain to −96 dB to mute.
Float WAV preserves samples above full scale. Leave headroom before integer
FLAC export.

The implementation adapts [Meta's reference](https://github.com/facebookresearch/stem-fission/tree/68b464ecb92f6d6b60747e52a46279b77e401db5).
See the license notices in `comfy/ldm/stem_fission`.
