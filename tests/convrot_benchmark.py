"""Benchmark INT8 ConvRot models with --guess-settings and OpenTelemetry trace separation."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None


SUITE: list[dict[str, Any]] = [
    {
        "id": "flux3",
        "label": "Flux.3 Image Klein 4B",
        "workflow": "flux3-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0 (er_sde / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "6": {"width": 1024, "height": 1024},
            "8": {"steps": 2},
        },
    },
    {
        "id": "z_image_turbo",
        "label": "Z-Image Turbo 6B",
        "workflow": "z_image-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0 (euler / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "16": {"unet_name": "z_image_turbo_int8_convrot.safetensors"},
            "13": {"width": 1024, "height": 1024},
            "3": {"steps": 2},
        },
    },
    {
        "id": "moss_image",
        "label": "MOSS-Image SFT",
        "workflow": "moss-image-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 3.0 (euler / sgm_uniform)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "1": {"unet_name": "moss_image_sft_int8_convrot.safetensors"},
            "2": {"clip_name": "qwen3.5_9b_int8_convrot.safetensors"},
            "6": {"width": 1024, "height": 1024},
            "8": {"steps": 2},
        },
    },
    {
        "id": "fibo2",
        "label": "Fibo 2.0 Dev",
        "workflow": "fibo2-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 5.0 (euler / Fibo2Scheduler)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "1": {"unet_name": "fibo2_dev_int8_convrot.safetensors"},
            "6": {"width": 1024, "height": 1024},
            "8": {"steps": 2, "width": 1024, "height": 1024},
        },
    },
    {
        "id": "mage_flow",
        "label": "Mage-Flow",
        "workflow": "mage-flow-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 5.0 (euler / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "27": {"megapixels": 1.0},
            "12:6": {"steps": 2},
        },
    },
    {
        "id": "ming_image",
        "label": "Ming-Image 0.1 Design",
        "workflow": "ming-image-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0 (euler / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "80:21": {"steps": 2},
            "80:41": {"width": 1024, "height": 1024},
            "80:42": {"width": 1024, "height": 1024},
        },
    },
    {
        "id": "krea2",
        "label": "Krea 2 Turbo",
        "workflow": "krea2-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0 (res_multistep / normal)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "37": {"unet_name": "krea2_turbo_int8_convrot.safetensors"},
            "58": {"width": 1024, "height": 1024},
            "3": {"steps": 2},
        },
    },
    {
        "id": "ideogram4",
        "label": "Ideogram 4",
        "workflow": "ideogram4-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 7.0 (res_multistep / Ideogram4Scheduler)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "37": {"aspect_ratio": "1:1 (Square)", "megapixels": 1.0},
            "98:23": {"unet_name": "ideogram4_int8_convrot.safetensors"},
            "98:154": {"unet_name": "ideogram4_unconditional_int8_convrot.safetensors"},
            "98:14": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors"},
            "98:17": {"steps": 2, "width": 1024, "height": 1024},
        },
    },
    {
        "id": "qwen_image21",
        "label": "Qwen-Image 2.1",
        "workflow": "qwen-image21-int8-convrot-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 4.0 (euler / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "4": {"resolution": 1024},
            "5": {"steps": 2},
        },
    },
    {
        "id": "joyimage",
        "label": "JoyAI Image Edit",
        "workflow": "joyimage-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 4.0 (euler / simple)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "8": {"width": 1024, "height": 1024},
            "9": {"steps": 2},
        },
    },
    {
        "id": "boogu",
        "label": "Boogu Image Edit",
        "workflow": "boogu-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0 (res_multistep / normal)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "37": {"unet_name": "boogu_image_edit_int8_convrot.safetensors"},
            "38": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors"},
            "58": {"width": 1024, "height": 1024},
            "3": {"steps": 2},
        },
    },
    {
        "id": "qwen_image_layered",
        "label": "Qwen-Image Layered",
        "workflow": "qwen-image-layered-pipeline-0.json",
        "generation_args": "640×640, 2 layers, 2 steps, CFG 2.5 (euler / simple)",
        "expected_image_size": (640, 640),
        "overrides": {
            "83:3": {"steps": 2},
        },
    },
    {
        "id": "marigold_v2_depth",
        "label": "Marigold V2 Depth (Qwen-Image Edit 2509)",
        "workflow": "marigold-v2-depth-0.json",
        "generation_args": "1024×1024, 2 steps (euler, manual sigmas)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "2": {"width": 1024, "height": 1024},
        },
    },
    {
        "id": "minimax_h3_image",
        "label": "MiniMax H3 Image",
        "workflow": "minimax-h3-image-0.json",
        "generation_args": "4096×4096, 2 steps, CFG 1.0 (euler / simple)",
        "expected_image_size": (4096, 4096),
        "overrides": {
            "4": {"width": 4096, "height": 4096},
            "6": {"steps": 2},
        },
    },
    {
        "id": "flux2_dev",
        "label": "Flux.2 Dev 32B",
        "workflow": "flux2-0.json",
        "generation_args": "1024×1024, 2 steps, CFG 1.0, Flux guidance 4.0 (euler / Flux2Scheduler)",
        "expected_image_size": (1024, 1024),
        "overrides": {
            "12": {"unet_name": "flux2-dev-int8-convrot-simple.safetensors"},
            "47": {"width": 1024, "height": 1024},
            "48": {"steps": 2, "width": 1024, "height": 1024},
        },
    },
    {
        "id": "minimax_h3_fl2va",
        "expected_video": (1280, 704, 124, 24),
        "expected_audio_rate": 32000,
        "label": "MiniMax H3 FL2VA (Video+Audio)",
        "workflow": "minimax-h3-fl2va-0.json",
        "generation_args": "1280×704, 124 frames at 24 fps + audio, 2 steps, CFG 1.0 (res_multistep / simple)",
        "overrides": {
            "105:104": {"width": 1280, "height": 704, "length": 124},
            "105:13": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"},
            "105:9": {"steps": 2},
        },
    },
    {
        "id": "pan2_t2v",
        "label": "PAN 2 T2V 29B",
        "workflow": "pan2-t2v-0.json",
        "generation_args": "1248×704, 241 frames at 24 fps, 2 steps, CFG 5.0 (euler / simple)",
        "overrides": {
            "2": {"clip_name": "qwen3.5_9b_int8_convrot.safetensors"},
            "6": {"width": 1248, "height": 704, "length": 241},
            "7": {"steps": 2},
        },
    },
    {
        "id": "wan21_scail2",
        "label": "Wan 2.1 SCAIL-2 14B",
        "workflow": "wan21-scail2-0.json",
        "generation_args": "832×480, 81 frames at 8 fps, 2 steps, CFG 6.0 (euler / normal)",
        "overrides": {
            "1": {"unet_name": "wan2.1_14B_SCAIL_2_int8_convrot.safetensors"},
            "6": {"width": 832, "height": 480, "length": 81},
            "11": {"steps": 2},
        },
    },
    {
        "id": "seedvr2_3b",
        "label": "SeedVR2 3B",
        "workflow": "seedvr2-0.json",
        "generation_args": "512×512 to 2048×2048, 2 steps, CFG 1.0 (euler / simple)",
        "additional_nodes": {
            "upscale": {"class_type": "ImageScaleBy", "inputs": {
                "image": ["2", 0], "upscale_method": "bilinear", "scale_by": 4.0,
            }},
        },
        "overrides": {
            "3": {"resized_images": ["upscale", 0]},
            "10": {"original_resized_images": ["upscale", 0]},
            "6": {"unet_name": "seedvr2_3b_int8_convrot.safetensors"},
            "2": {"width": 512, "height": 512},
            "8": {"steps": 2},
        },
    },
    {
        "id": "yue2",
        "expected_audio_rate": 48000,
        "label": "YuE2 3B Music",
        "workflow": "yue2-int8-convrot-0.json",
        "generation_args": "Up to 30 s stereo audio, 2 steps, CFG 1.0 (euler / simple)",
        "overrides": {
            "2": {"max_duration": 30.0},
            "5": {"steps": 2},
        },
    },
    {
        "id": "minimax_music3",
        "expected_audio_rate": 44100,
        "label": "MiniMax Music 3",
        "workflow": "minimax-music3-0.json",
        "generation_args": "Up to 30 s stereo audio, 2 steps, basic guider (res_multistep / simple)",
        "overrides": {
            "3": {"max_duration": 30.0},
            "8": {"steps": 2},
        },
    },
    {
        "id": "magi2_t2va",
        "expected_video": (896, 512, 125, 12.5),
        "expected_audio_rate": 44100,
        "label": "MAGI-2 Preview 114B MoE (Video+Audio)",
        "workflow_dir": "comfy/ldm/magi2/workflows",
        "workflow": "magi2-t2va-0.json",
        "generation_args": "896×512, 125 frames at 12.5 fps + stereo audio, 2 steps (uni_pc_flow / flow_unipc)",
        "overrides": {
            "7": {"width": 896, "height": 512, "seconds": 10.0},
            "12": {"steps": 2},
        },
    },
    {
        "id": "magi2_refiner",
        "expected_video": (1920, 1088, 249, 25),
        "expected_audio_rate": 44100,
        "label": "MAGI-2 Preview + Refiner (1088p)",
        "workflow_dir": "comfy/ldm/magi2/workflows",
        "workflow": "magi2-i2va-refiner-0.json",
        "generation_args": "896×512, 125 frames at 12.5 fps -> 1920×1088, 249 frames at 25 fps + audio, 2+2 steps (uni_pc_flow / flow_unipc)",
        "overrides": {
            "7": {"width": 896, "height": 512, "seconds": 10.0},
            "12": {"steps": 2},
            "42": {"steps": 2},
        },
    },
]

_LOADER_NODE_TYPES = frozenset({
    "UNETLoader",
    "CLIPLoader",
    "DualCLIPLoader",
    "TripleCLIPLoader",
    "QuadrupleCLIPLoader",
    "VAELoader",
    "CheckpointLoaderSimple",
    "LoraLoader",
    "LoraLoaderModelOnly",
    "ModelPatchLoader",
    "CLIPVisionLoader",
    "ConditioningLoader",
    "CLIPTextEncode",
    "CLIPTextEncodeFlux",
    "CLIPTextEncodeSD3",
    "Magi2ImageToVideo",
    "MiniMaxH3ImageConditioning",
    "YuE2GenerateMusic",
})

_SAMPLER_NODE_TYPES = frozenset({
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "SamplerCustomAdvanced",
})

_DECODE_NODE_TYPES = frozenset({
    "VAEDecode",
    "VAEDecodeTiled",
    "VAEDecodeAudio",
    "LTXVAudioVAEDecode",
    "PixelLatentToImage",
})


def _mem_available_bytes() -> int:
    try:
        if psutil is not None:
            return int(psutil.virtual_memory().available)
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _rocm_used_vram_bytes() -> int:
    try:
        for card in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"):
            return int(card.read_text().strip())
    except Exception:
        pass
    return 0


def record_visible_cuda_devices(path: Path) -> None:
    """Record the worker's CUDA visibility after ComfyUI has applied its device settings."""
    import torch

    if torch.version.cuda is None:
        return
    uuids = []
    for index in range(torch.cuda.device_count()):
        uuid = str(torch.cuda.get_device_properties(index).uuid)
        uuids.append(uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}")
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(uuids), encoding="utf-8")
    temporary.replace(path)


class PeakMemoryTracker:
    def __init__(self, cuda_devices_file: Path, interval: float = 0.1):
        self.cuda_devices_file = cuda_devices_file
        self.interval = interval
        self.peak_rss_bytes = 0
        self.peak_vram_bytes = 0
        self.start_mem_available_bytes = _mem_available_bytes()
        self.min_mem_available_bytes = self.start_mem_available_bytes
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._nvml_handles: list[Any] | None = None

    def _poll(self) -> None:
        proc = psutil.Process() if psutil is not None else None
        while not self._stop.is_set():
            try:
                avail = _mem_available_bytes()
                if avail > 0:
                    self.min_mem_available_bytes = min(self.min_mem_available_bytes, avail)
                if proc is not None and psutil is not None:
                    family = [proc] + proc.children(recursive=True)
                    rss = 0
                    for p in family:
                        try:
                            rss += p.memory_info().rss
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
                    self.peak_rss_bytes = max(self.peak_rss_bytes, rss)

                if self._nvml is not None:
                    if self._nvml_handles is None and self.cuda_devices_file.is_file():
                        uuids = json.loads(self.cuda_devices_file.read_text(encoding="utf-8"))
                        handles = []
                        for uuid in uuids:
                            try:
                                handle = self._nvml.nvmlDeviceGetHandleByUUID(uuid)
                            except (self._nvml.NVMLError_NotFound, self._nvml.NVMLError_InvalidArgument):
                                handle = self._nvml.nvmlDeviceGetHandleByUUID(uuid.replace("GPU-", "MIG-", 1))
                            handles.append(handle)
                        self._nvml_handles = handles
                    total_vram = 0
                    for handle in self._nvml_handles or ():
                        try:
                            info = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                            total_vram += int(info.used)
                        except self._nvml.NVMLError:
                            pass
                    self.peak_vram_bytes = max(self.peak_vram_bytes, total_vram)
                else:
                    rocm_vram = _rocm_used_vram_bytes()
                    if rocm_vram > 0:
                        self.peak_vram_bytes = max(self.peak_vram_bytes, rocm_vram)
            except Exception:
                pass
            time.sleep(self.interval)

    def __enter__(self) -> PeakMemoryTracker:
        try:
            import pynvml

            pynvml.nvmlInit()
            if pynvml.nvmlDeviceGetCount():
                self._nvml = pynvml
        except Exception:
            pass
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def parse_trace_phases(trace_path: Path) -> dict[str, Any]:
    if not trace_path.exists():
        return {}
    load_ms = 0.0
    sampling_node_ms = 0.0
    sampler_invoke_ms = 0.0
    decode_ms = None
    execute_prompt_ms = 0.0
    prompt_error = None
    sampler_spans: list[dict[str, Any]] = []
    node_spans: list[dict[str, Any]] = []
    decode_span_ids: set[str] = set()
    all_spans: list[dict[str, Any]] = []

    for line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            span = json.loads(line)
        except json.JSONDecodeError:
            continue
        all_spans.append(span)

    sampling_parents = {
        (s.get("trace_id"), s["span_id"]): s.get("attributes") or {}
        for s in all_spans if s.get("name") == "Sampling" and s.get("span_id")
    }
    for span in all_spans:
        name = span.get("name")
        dur = float(span.get("duration_ms") or 0.0)
        attrs = span.get("attributes") or {}
        if name == "Execute Prompt":
            execute_prompt_ms = max(execute_prompt_ms, dur)
            if (span.get("status") or {}).get("status_code") == "ERROR":
                for event in span.get("events") or []:
                    if event.get("name") == "exception":
                        prompt_error = (event.get("attributes") or {}).get("exception.type")
                        if prompt_error:
                            break
        elif name == "Sampler Invoke":
            sampler_invoke_ms += dur
            parent = sampling_parents.get((span.get("trace_id"), span.get("parent_span_id")), {})
            sampler_spans.append({
                "duration_ms": dur,
                "seed": attrs.get("sampling.seed", parent.get("sampling.seed")),
                "cfg": parent.get("sampling.cfg"),
                "steps": attrs.get("sampling.steps"),
                "elapsed_seconds": attrs.get("sampling.elapsed_seconds"),
                "seconds_per_step": attrs.get("sampling.seconds_per_step"),
                "sampler": attrs.get("sampler.class"),
            })
        elif name == "Execute Node":
            ct = attrs.get("class_type", "")
            node_spans.append({"class_type": ct, "duration_ms": dur})
            if ct in _LOADER_NODE_TYPES or "Loader" in ct or "Encode" in ct:
                load_ms += dur
            elif ct in _SAMPLER_NODE_TYPES or "Sampler" in ct:
                sampling_node_ms += dur
            elif ct in _DECODE_NODE_TYPES or "Decode" in ct:
                if span.get("duration_ms") is not None:
                    decode_ms = (decode_ms or 0.0) + dur
                if span.get("span_id"):
                    decode_span_ids.add(span["span_id"])

    load_in_decode_ms = sum(
        float(s.get("duration_ms") or 0.0)
        for s in all_spans
        if s.get("name") == "Load Models GPU" and s.get("parent_span_id") in decode_span_ids
    )
    if decode_ms is not None:
        decode_ms = max(0.0, decode_ms - load_in_decode_ms)
    # In ComfyUI, lazy model loading + GPU placement often happens inside prepare_sampling
    # at the start of the KSampler / SamplerCustomAdvanced node before Sampler Invoke.
    lazy_load_in_sampler_ms = max(0.0, sampling_node_ms - sampler_invoke_ms)
    total_load_seconds = (load_ms + lazy_load_in_sampler_ms + load_in_decode_ms) / 1000.0
    return {
        "prompt_error": prompt_error,
        "execute_prompt_seconds": execute_prompt_ms / 1000.0,
        "load_and_encode_seconds": total_load_seconds,
        "explicit_loader_nodes_seconds": load_ms / 1000.0,
        "sampler_prepare_load_seconds": lazy_load_in_sampler_ms / 1000.0,
        "sampler_invoke_seconds": sampler_invoke_ms / 1000.0,
        "vae_decode_seconds": decode_ms / 1000.0 if decode_ms is not None else None,
        "sampler_spans": sampler_spans,
        "node_spans": node_spans,
    }


def prepare_workflow(spec: dict[str, Any], repo_root: Path) -> tuple[dict[str, Any], list[str]]:
    wf_path = repo_root / spec.get("workflow_dir", "tests/inference/workflows") / spec["workflow"]
    workflow = json.loads(wf_path.read_text(encoding="utf-8"))
    workflow = copy.deepcopy(workflow)
    src_img = repo_root / "tests" / "custom_nodes" / "test_data" / "president_official_portrait_hires2-1-1024x1024.jpg"
    input_dir = repo_root / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    dst_img = input_dir / src_img.name
    if src_img.exists() and not dst_img.exists():
        shutil.copyfile(src_img, dst_img)
    local_img = str(src_img)
    for node in workflow.values():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            val = node["inputs"].get("value")
            if isinstance(val, str) and val.startswith(("http://", "https://", "pkg://tests.custom_nodes.test_data/")):
                node["inputs"]["value"] = local_img
            img_val = node["inputs"].get("image")
            if isinstance(img_val, str) and (img_val == "reference.png" or img_val.startswith("pkg://tests.custom_nodes.test_data/")):
                node["inputs"]["image"] = src_img.name

    for node_id, node in spec.get("additional_nodes", {}).items():
        if node_id in workflow:
            raise ValueError(f"Duplicate benchmark node {node_id}")
        workflow[node_id] = copy.deepcopy(node)

    for node_id, patch_inputs in spec.get("overrides", {}).items():
        inputs = workflow[node_id]["inputs"]
        if unknown := patch_inputs.keys() - inputs.keys():
            raise ValueError(f"{spec['workflow']} node {node_id} has no inputs {sorted(unknown)}")
        inputs.update(patch_inputs)

    checkpoints: list[str] = []
    for node in workflow.values():
        if not isinstance(node, dict):
            continue
        for val in (node.get("inputs") or {}).values():
            if isinstance(val, str) and val.endswith((".safetensors", ".safetensors.index.json", ".gguf", ".ckpt", ".pth")):
                if val not in checkpoints:
                    checkpoints.append(val)
    return workflow, checkpoints


def _media_files(directory: Path) -> dict[str, tuple[int, int]]:
    media = {}
    suffixes = {".png", ".webp", ".jpg", ".jpeg", ".flac", ".wav", ".mp3", ".ogg", ".mp4", ".webm", ".mkv"}
    for path in directory.rglob("*"):
        if path.suffix.lower() in suffixes and path.is_file():
            stat = path.stat()
            if stat.st_size:
                media[path.relative_to(directory).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return media


def _seedvr_restoration_error(workflow: dict, output: Path) -> str | None:
    import numpy as np
    from PIL import Image

    resize = workflow["2"]["inputs"]
    scale = workflow.get("upscale", {}).get("inputs", {}).get("scale_by", 1)
    expected = (round(resize["width"] * scale), round(resize["height"] * scale))
    try:
        with Image.open(workflow["1"]["inputs"]["value"]) as source, Image.open(output) as restored:
            if restored.size != expected:
                return f"Expected a {expected[0]}×{expected[1]} restoration, got {restored.width}×{restored.height}"
            reference, actual = (
                np.asarray(im.convert("RGB").resize((64, 64), Image.Resampling.BOX), dtype=np.float32)
                for im in (source, restored)
            )
    except OSError as error:
        return f"Could not read the SeedVR2 reference or output: {error}"

    # At thumbnail scale a successful restoration preserves the source portrait.
    # A solid fill using the source's mean color is the baseline for this check.
    baseline = np.square(reference - reference.mean(axis=(0, 1))).mean()
    if np.square(actual - reference).mean() >= baseline:
        return "Restored portrait differs from the reference as much as a solid fill or more"
    # Tiled VAE output can preserve most of the portrait while losing an entire band.
    for axis in (0, 1):
        for source_band, output_band in zip(np.split(reference, 4, axis), np.split(actual, 4, axis)):
            baseline = source_band.var(axis=(0, 1)).mean()
            if baseline > 0 and np.square(output_band - source_band).mean() >= baseline:
                return "A band of the restored portrait differs from the reference as much as a solid fill or more"
    return None


def _video_output_error(output: Path, expected: tuple[int, int, int, float], audio_rate: int) -> str | None:
    import av

    width, height, frames, fps = expected
    try:
        with av.open(str(output)) as movie:
            if len(movie.streams.video) != 1 or len(movie.streams.audio) != 1:
                return "Expected one video stream and one audio stream"
            video, audio = movie.streams.video[0], movie.streams.audio[0]
            if audio.rate != audio_rate or audio.layout.name != "stereo":
                return f"Expected {audio_rate} Hz stereo audio, got {audio.rate} Hz {audio.layout.name}"
            if (video.width, video.height, video.average_rate) != (width, height, fps):
                return f"Expected {width}×{height} at {fps} fps"
            frame_count = 0
            audio_seconds = 0.0
            first_pts = None
            for packet in movie.demux(video, audio):
                for frame in packet.decode():
                    if packet.stream == audio:
                        audio_seconds += frame.samples / frame.sample_rate
                        continue
                    if frame.pts is None or (frame.width, frame.height) != (width, height):
                        return "Invalid video frame timestamp or dimensions"
                    timestamp = frame.pts * frame.time_base
                    if first_pts is None:
                        first_pts = timestamp
                    if abs(float(timestamp - first_pts) - frame_count / fps) > float(frame.time_base) + 1e-9:
                        return f"Unexpected timestamp at frame {frame_count}"
                    frame_count += 1
            if frame_count != frames:
                return f"Expected {frames} frames, decoded {frame_count}"
            # The last video tick and audio codec padding may extend either stream.
            if audio_seconds <= 0 or abs(audio_seconds - frames / fps) > 1 / fps + 1024 / audio.rate:
                return f"Audio duration {audio_seconds:.3f} s differs from video duration {frames / fps:.3f} s"
    except (OSError, ValueError, av.error.FFmpegError) as error:
        return f"Could not decode benchmark video: {error}"
    return None


def _music_output_error(output, rate, max_seconds):
    import av

    try:
        with av.open(str(output)) as music:
            if len(music.streams) != 1 or len(music.streams.audio) != 1:
                return "Expected one music track"
            track = music.streams.audio[0]
            if track.rate != rate or track.layout.name != "stereo":
                return f"Expected {rate} Hz stereo audio, got {track.rate} Hz {track.layout.name}"
            samples = sum(frame.samples for frame in music.decode(track))
            if not 0 < samples <= round(rate * max_seconds):
                return f"Decoded {samples / rate:.3f} seconds of music with a {max_seconds} second cap"
            if track.duration is not None and samples != round(track.duration * track.time_base * rate):
                return "Decoded music length differs from the audio stream duration"
    except (OSError, ValueError, av.error.FFmpegError) as error:
        return f"Could not decode benchmark music: {error}"
    return None


def _animation_output_error(output, latent_inputs, fps):
    from PIL import Image

    size = (latent_inputs["width"], latent_inputs["height"])
    frame_count = latent_inputs["length"]
    elapsed_ms = 0
    ticks = 0
    try:
        with Image.open(output) as animation:
            if animation.size != size:
                return f"Expected animation dimensions {size}, got {animation.size}"
            for i in range(animation.n_frames):
                animation.seek(i)
                animation.load()
                elapsed_ms += animation.info.get("duration", 0)
                # WebP can combine consecutive identical frames into one longer frame.
                next_tick = round(elapsed_ms * fps / 1000)
                if next_tick <= ticks or elapsed_ms != round(next_tick * 1000 / fps):
                    return f"Unexpected frame duration at animation frame {i}"
                ticks = next_tick
    except (OSError, ValueError, EOFError) as error:
        return f"Could not decode benchmark animation: {error}"
    if ticks != frame_count:
        return f"Expected {frame_count} animation frames at {fps} fps, decoded {ticks} ticks"
    return None


def _output_error(spec, workflow, directory, names):
    if "expected_image_size" in spec:
        from PIL import Image

        expected = spec["expected_image_size"]
        layered = spec["id"] == "qwen_image_layered"
        count = 3 if layered else 1  # The two-layer preset also saves its background.
        if len(names) != count:
            return f"Expected {count} benchmark images, got {len(names)}"
        has_detail = False
        try:
            for name in names:
                with Image.open(directory / name) as image:
                    if image.size != expected or image.n_frames != 1:
                        return f"Expected a single frame at {expected}, got {image.n_frames} at {image.size}"
                    if layered and "A" not in image.getbands():
                        return f"Missing alpha channel in layer {name}"
                    image.load()
                    # Premultiplied RGB ignores hidden colors while preserving visible alpha edges.
                    bands = image.convert("RGBA").convert("RGBa") if layered else image.convert("RGB")
                    if any(low != high for low, high in bands.getextrema()):
                        has_detail = True
            if not has_detail:
                return "All benchmark images are spatially uniform"
        except (OSError, ValueError, EOFError) as error:
            return f"Could not decode benchmark image: {error}"
    if spec["id"] in ("pan2_t2v", "wan21_scail2"):
        if len(names) != 1:
            return "Expected one animated WebP"
        saver = next(node for node in workflow.values() if node["class_type"] == "SaveAnimatedWEBP")
        return _animation_output_error(directory / names[0], workflow["6"]["inputs"], saver["inputs"]["fps"])
    if "expected_video" in spec:
        if len(names) != 1:
            return "Expected one video with audio"
        return _video_output_error(directory / names[0], spec["expected_video"], spec["expected_audio_rate"])
    if "expected_audio_rate" in spec:
        if len(names) != 1:
            return "Expected one music file"
        max_seconds = next(node["inputs"]["max_duration"] for node in workflow.values() if "max_duration" in node["inputs"])
        return _music_output_error(directory / names[0], spec["expected_audio_rate"], max_seconds)
    if spec["id"] == "seedvr2_3b":
        for name in names:
            if error := _seedvr_restoration_error(workflow, directory / name):
                return error
    return None


def _sampling_error(sampler_ids, measurements, trace):
    expected = sorted(sampler_ids)
    measured = sorted(str(row.get("node_id")) for row in measurements)
    if not expected or measured != expected:
        return f"Expected step 2 timings for nodes {expected}, measured {measured}"
    steps = [span.get("steps") for span in trace.get("sampler_spans", [])]
    if steps != [2] * len(expected):
        return f"Expected two steps per sampler, trace recorded {steps}"
    return None


def run_single_model(spec: dict[str, Any], repo_root: Path, out_dir: Path, extra_args: list[str]) -> dict[str, Any]:
    model_dir = out_dir / spec["id"]
    model_dir.mkdir(parents=True, exist_ok=True)
    result_file = model_dir / "result.json"
    default_allocator = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    allocator_env = default_allocator.copy()
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        if value := os.environ.get(key, "").strip():
            allocator_env[key] = value
    workflow, checkpoints = prepare_workflow(spec, repo_root)
    is_distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    is_worker = is_distributed and int(os.environ["RANK"]) != 0
    wf_file = model_dir / "workflow.json"
    trace_file = model_dir / "traces.jsonl"
    sampler_ids = {node_id for node_id, node in workflow.items() if node["class_type"] in _SAMPLER_NODE_TYPES}
    previous_media = _media_files(model_dir) if not is_worker else {}
    if not is_distributed and result_file.exists():
        try:
            existing = json.loads(result_file.read_text(encoding="utf-8"))
            outputs = existing.get("output_files")
            if outputs is None:
                # Older results have no manifest. Only consider media written during that run.
                start = wf_file.stat().st_mtime_ns
                end = result_file.stat().st_mtime_ns
                outputs = [name for name, (_, modified) in previous_media.items() if start <= modified <= end]
            if (
                outputs and all(name in previous_media for name in outputs)
                and existing.get("offline") is True
                and existing.get("local_run_directory") is True
                and existing.get("status") == "success"
                and existing.get("returncode") == 0
                and existing.get("step2_seconds") is not None
                and _sampling_error(sampler_ids, existing.get("step_measurements", []), existing.get("trace_summary", {})) is None
                and existing.get("generation_args") == spec["generation_args"]
                and existing.get("extra_args") == extra_args
                and existing.get("allocator_env", default_allocator) == allocator_env
                and json.loads(wf_file.read_text(encoding="utf-8")) == workflow
            ):
                if _output_error(spec, workflow, model_dir, outputs) is None:
                    # Older runs used zero for an absent decode span.
                    if existing.get("vae_decode_seconds") == 0 and trace_file.is_file():
                        if parse_trace_phases(trace_file)["vae_decode_seconds"] is None:
                            existing["vae_decode_seconds"] = None
                            existing["trace_summary"]["vae_decode_seconds"] = None
                            existing["output_files"] = outputs
                            result_file.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
                    return existing
        except (OSError, json.JSONDecodeError):
            pass
    result_file.unlink(missing_ok=True)
    steps_file = model_dir / "steps.jsonl"
    for old in (trace_file, steps_file, model_dir / "cuda-devices.json"):
        old.unlink(missing_ok=True)

    runner_code = "\n".join([
        "import os, sys",
        f"sys.path.insert(0, {str(repo_root)!r})",
        "from comfy.component_model import setup as _setup",
        "_orig_post = _setup.setup_post_torch",
        "def _post(cfg):",
        "    _orig_post(cfg)",
        "    from tests.convrot_benchmark import record_visible_cuda_devices",
        "    from pathlib import Path",
        "    record_visible_cuda_devices(Path(os.environ['COMFY_BENCHMARK_CUDA_DEVICES']))",
        "    from tests.inference_benchmark import install_benchmark",
        "    _setup._bench_patches = install_benchmark(os.environ['COMFY_BENCHMARK_PATH'])",
        "_setup.setup_post_torch = _post",
        "from comfy.cmd.cli import entrypoint",
        "entrypoint()",
    ])
    # Synchronous trace writes on a shared mount can dominate the measured workflow.
    with tempfile.TemporaryDirectory(prefix="comfy-benchmark-") as scratch:
        local_dir = Path(scratch).resolve()
        local_workflow = local_dir / "workflow.json"
        local_workflow.write_text(json.dumps(workflow, indent=2), encoding="utf-8")
        cuda_devices_file = local_dir / "cuda-devices.json"
        cmd = [
            sys.executable,
            "-c",
            runner_code,
            "workflows",
            "run",
            str(local_workflow),
            "--output-directory",
            str(local_dir),
            "--guess-settings",
            "--disable-known-models",
            "--disable-all-custom-nodes",
            "--otel-exporter-otlp-endpoint",
            (local_dir / "traces.jsonl").as_uri(),
            "--logging-level",
            "INFO",
            *extra_args,
        ]
        env = os.environ.copy()
        env["COMFY_BENCHMARK_PATH"] = str(local_dir / "steps.jsonl")
        env["COMFY_BENCHMARK_CUDA_DEVICES"] = str(cuda_devices_file)
        env.update(allocator_env)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

        started = time.monotonic()
        with PeakMemoryTracker(cuda_devices_file) as tracker, (local_dir / "run.log").open("w", encoding="utf-8") as log_stream:
            proc = subprocess.Popen(cmd, cwd=str(repo_root), env=env, stdout=log_stream, stderr=subprocess.STDOUT)
            returncode = proc.wait()
        wall_seconds = time.monotonic() - started
        output_files = [] if is_worker else sorted(_media_files(local_dir))
        shutil.copytree(local_dir, model_dir, dirs_exist_ok=True)

    step_rows = [
        json.loads(line)
        for line in steps_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if steps_file.exists() else []
    trace_summary = parse_trace_phases(trace_file)
    decode_seconds = trace_summary.get("vae_decode_seconds")
    step2_seconds = step_rows[-1]["second_step_seconds"] if step_rows else None
    measured_ids = {str(row["node_id"]) for row in step_rows}
    missing_sampler_ids = sorted(sampler_ids - measured_ids) if not is_worker else []

    sampling_error = None if is_worker else _sampling_error(sampler_ids, step_rows, trace_summary)
    success = returncode == 0 and sampling_error is None and (is_worker or bool(output_files))
    output_error = None
    if success and not is_worker:
        output_error = _output_error(spec, workflow, model_dir, output_files)
        success = output_error is None
    unified_delta_gib = max(0.0, (tracker.start_mem_available_bytes - tracker.min_mem_available_bytes) / (1024 ** 3))
    peak_vram_gib = tracker.peak_vram_bytes / (1024 ** 3) if tracker.peak_vram_bytes > 0 else unified_delta_gib

    result = {
        "id": spec["id"],
        "label": spec["label"],
        "workflow": spec["workflow"],
        "generation_args": spec["generation_args"],
        "checkpoints": checkpoints,
        "extra_args": extra_args,
        "offline": True,
        "local_run_directory": True,
        "allocator_env": allocator_env,
        "status": "success" if success else "failed",
        "output_files": output_files,
        "output_error": output_error,
        "returncode": returncode,
        "missing_sampler_ids": missing_sampler_ids,
        "sampling_error": sampling_error,
        "wall_seconds": round(wall_seconds, 3),
        "step2_seconds": round(step2_seconds, 4) if step2_seconds is not None else None,
        "iterations_per_second": round(1.0 / step2_seconds, 4) if step2_seconds and step2_seconds > 0 else None,
        "load_and_encode_seconds": round(trace_summary.get("load_and_encode_seconds", 0.0), 3),
        "sampler_invoke_seconds": round(trace_summary.get("sampler_invoke_seconds", 0.0), 3),
        "vae_decode_seconds": round(decode_seconds, 3) if decode_seconds is not None else None,
        "peak_vram_gib": round(peak_vram_gib, 2),
        "peak_rss_gib": round(tracker.peak_rss_bytes / (1024 ** 3), 2),
        "min_mem_available_gib": round(tracker.min_mem_available_bytes / (1024 ** 3), 2),
        "step_measurements": step_rows,
        "trace_summary": trace_summary,
    }
    (model_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=str, default="all", help="Comma-separated model IDs or 'all'")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for results and traces")
    parser.add_argument("--repo-root", type=Path, default=None, help="ComfyUI checkout root containing tests/inference/workflows")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arguments passed to comfyui workflows run")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve() if args.repo_root is not None else Path(__file__).resolve().parents[1]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = None if args.model == "all" else [m.strip() for m in args.model.split(",") if m.strip()]
    by_id = {s["id"]: s for s in SUITE}
    if selected_ids is not None and (unknown := set(selected_ids) - by_id.keys()):
        parser.error(f"unknown benchmark models: {', '.join(sorted(unknown))}")
    specs = list(SUITE) if selected_ids is None else [by_id[m] for m in selected_ids]

    summary: list[dict[str, Any]] = []
    for spec in specs:
        sys.stdout.write(f"[BENCHMARK] Starting {spec['id']} ({spec['label']}) -> {spec['generation_args']}\n")
        sys.stdout.flush()
        res = run_single_model(spec, repo_root, args.out_dir, args.extra_arg)
        summary.append(res)
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        decode = res.get("vae_decode_seconds")
        decode_time = f"{decode}s" if decode is not None else "unrecorded"
        sys.stdout.write(
            f"[BENCHMARK] Finished {spec['id']}: status={res['status']} "
            f"step2={res['step2_seconds']}s load={res['load_and_encode_seconds']}s "
            f"decode={decode_time} peak_vram={res['peak_vram_gib']}GiB\n"
        )
        if res["status"] != "success":
            if res.get("returncode"):
                reason = res.get("trace_summary", {}).get("prompt_error") or f"exit code {res['returncode']}"
                sys.stdout.write(f"[BENCHMARK] Workflow failed: {reason}\n")
            elif res.get("sampling_error"):
                sys.stdout.write(f"[BENCHMARK] {res['sampling_error']}\n")
            err_log = (args.out_dir / spec["id"] / "run.log")
            if err_log.exists():
                sys.stdout.write(err_log.read_text(encoding="utf-8", errors="replace")[-1500:] + "\n")
        sys.stdout.flush()
    if any(result["status"] != "success" for result in summary):
        sys.exit(1)


if __name__ == "__main__":
    main()
