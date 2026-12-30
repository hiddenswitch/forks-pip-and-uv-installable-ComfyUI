import json
from pathlib import Path, PurePosixPath

import pytest

from comfy import model_downloader as downloader
from comfy.cmd.list_models import _check_exists, _models_from_known, workflow_model_references
from comfy.cmd.workflow_templates import _populate_supported_params, _templates_from_package, resolve_template
from comfy.cli_args_types import Configuration
from comfy.entrypoints.workflow import _apply_overrides
from comfy.execution_context import current_execution_context

PREVIEW = "magi2_preview_int8_convrot.safetensors.index.json"


@pytest.mark.parametrize("name,task", [
    ("magi2-t2va", "text-to-video"),
    ("magi2-i2va-refiner", "image-to-video"),
])
def test_magi2_cli_templates(name, task):
    template, = [item for item in _templates_from_package() if item.template_id == name]
    _populate_supported_params([template])
    assert template.task == task
    assert {"prompt", "negative-prompt", "seed", "steps", "width", "height"} <= set(template.supported_params)
    path = Path(resolve_template(name))
    assert path == Path(template.path)
    graph = json.loads(path.read_text(encoding="utf-8"))
    assert "https://" not in json.dumps(graph)
    models = {key: model for _, key, model in workflow_model_references([graph])}
    expected = {PREVIEW, "qwen3.5_27b_int8_convrot.safetensors", "magi2_turbo_vae.safetensors", "stable-audio-open-1.0.safetensors"}
    graph = _apply_overrides(graph, Configuration(
        prompt="rain", negative_prompt="blur", width=256, height=160,
        image=["frame.png"] if task == "image-to-video" else None, set=["7.inputs.seconds=1.0"],
    ))
    assert graph["7"]["inputs"]["seconds"] == 1.0
    assert graph["6"]["inputs"]["text"] == "blur"
    assert graph["7"]["inputs"]["width"] == 256 and graph["7"]["inputs"]["height"] == 160
    if task == "image-to-video":
        expected.update({"magi2_refiner_int8_convrot.safetensors", "magi2_wan2.2_vae_fp32.safetensors"})
        assert graph["9"] == {"class_type": "LoadImage", "inputs": {"image": "frame.png"}}
        assert graph["5"]["inputs"]["prompt"] == "rain"
        assert graph["5"]["inputs"]["width"] == 256 and graph["5"]["inputs"]["height"] == 160
        assert graph["31"]["inputs"]["width"] == 1920
        assert graph["42"]["inputs"]["steps"] == 5
    else:
        assert graph["5"]["inputs"]["text"] == "rain"
    assert graph["12"]["inputs"]["steps"] == 100
    assert set(models) == expected
    assert len(models[PREVIEW].companion_files) == 3
    assert all(model.revision and model.size for model in models.values())


def test_magi2_index_requires_all_shards_even_on_first_download(tmp_path, monkeypatch):
    folder = "diffusion_models"
    item, = [model for model in downloader.KNOWN_UNET_MODELS if str(model) == PREVIEW]
    uri, = [m.uri for m in _models_from_known() if m.filename == PREVIEW]
    assert uri == f"known://{folder}/{PREVIEW}"
    root = tmp_path / "models"
    root.mkdir()
    cache = tmp_path / "snapshot"
    index = cache / item.filename
    index.parent.mkdir(parents=True)
    shards = {str(i): PurePosixPath(name).name for i, name in enumerate(item.companion_files)}
    index.write_text(json.dumps({"weight_map": shards}))
    monkeypatch.setitem(current_execution_context().configuration, "disable_known_models", False)
    monkeypatch.setattr(downloader, "_original_get_full_path", lambda *_: None, raising=False)
    monkeypatch.setattr(downloader.folder_paths, "get_folder_paths", lambda _: [str(root)])
    downloaded = []

    def fetch(filename, revision, local_files_only=False, **kwargs):
        assert revision == item.revision
        assert filename in (item.filename, *item.companion_files)
        path = cache / filename
        if not path.is_file():
            if local_files_only:
                raise downloader.LocalEntryNotFoundError(filename)
            downloaded.append(filename)
            if filename == item.companion_files[-1] and len(downloaded) == 3:
                raise OSError("interrupted shard")
            path.write_bytes(b"weights")
        return str(path)

    monkeypatch.setattr(downloader, "hf_hub_download", fetch)
    assert not _check_exists(folder, PREVIEW, uri)
    assert not downloaded and not list(root.iterdir())
    with pytest.raises(OSError, match="interrupted shard"):
        downloader.get_or_download(folder, PREVIEW)
    assert downloaded == list(item.companion_files)
    monkeypatch.setattr(downloader, "_original_get_full_path", lambda *_: str(root / PREVIEW))
    assert not _check_exists(folder, PREVIEW, uri)
    resolved = Path(downloader.get_or_download(folder, PREVIEW))
    assert all((resolved.parent / name).is_file() for name in shards.values())
    assert downloaded == [*item.companion_files, item.companion_files[-1]]
    assert _check_exists(folder, PREVIEW, uri)
