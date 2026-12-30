# MAGI-2 video with stereo audio

Two API workflows ship in the Python package. Both use the native Qwen3.5-27B
text encoder, INT8 ConvRot preview model, Turbo VAE and Stable Audio Open
decoder. The image workflow also uses the FP32 Wan 2.2 VAE to encode the
reference frame and a separate INT8 refiner for the video.

| CLI template | Default output | Sampling |
| --- | --- | --- |
| [`magi2-t2va`](../comfy/ldm/magi2/workflows/magi2-t2va-0.json) | 896×512, 125 frames at 12.5 fps, 44.1 kHz stereo | 100 preview steps |
| [`magi2-i2va-refiner`](../comfy/ldm/magi2/workflows/magi2-i2va-refiner-0.json) | 1920×1088, 249 frames at 25 fps, 44.1 kHz stereo | 100 preview steps and 5 refiner steps |

## Stage the weights

The image workflow includes every model used by the text workflow. Download it
once while connected. For text alone substitute `magi2-t2va` in both commands.

```sh
comfyui models from-workflow magi2-i2va-refiner
comfyui models from-workflow magi2-i2va-refiner --dry-run
```

The dry run prints available files to standard output and missing files to
standard error. A complete image workflow lists six model references. The
preview reference is an index with three required weight shards. Keep them
beside the index when copying a model directory to an offline machine.
The complete set needs about 148 GiB of disk space. When moving a cache
containing symlinks, copy the target files too. Use the same
`--base-directory` for staging and rendering.

## Render offline

```sh
comfyui workflows run magi2-t2va --disable-known-models --disable-all-custom-nodes \
  --prompt "A stream bubbles between mossy stones. Two birds call across the water."

comfyui workflows run magi2-i2va-refiner --disable-known-models --disable-all-custom-nodes \
  --input-directory /absolute/path/to/images --image reference.png \
  --prompt "The camera pulls back slowly. Leaves rustle in the wind."
```

The default clip length is ten seconds. For a quick loading check, use
`--set 7.inputs.seconds=1.0 --width 256 --height 160 --steps 2` on the text
workflow. Evaluate quality with the default step counts. For image input,
`--width` and `--height` apply to both the reference and the preview.
The refiner has its own size, for example
`--set 31.inputs.width=1024 --set 31.inputs.height=576`.
Use `--steps-1` and `--steps-2` to change the two schedules independently.

The output goes to `output/video`. The preview transformer alone holds
107.6 GiB of INT8 weights. Offloading on a smaller card can involve repeated
reads from disk. See [distributed inference](distributed.md) for tensor and
pipeline parallelism and [benchmarks](benchmarks.md) for measured runtimes.
