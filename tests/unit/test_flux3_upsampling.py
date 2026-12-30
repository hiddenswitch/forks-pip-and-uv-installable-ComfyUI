import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args_types import Configuration
from comfy.cmd.list_models import workflow_model_references
from comfy.cmd.workflow_templates import _build_example_invocation, _populate_supported_params, _templates_from_package, resolve_template
from comfy.component_model.prompt_utils import replace_images, replace_prompt_text
from comfy.entrypoints.workflow import _apply_overrides
from comfy.ldm.flux3 import pup
from comfy_extras.nodes.nodes_textgen import Flux3PromptUpsampler


def test_flux3_system_prompts_match_bfl():
    data = Path(pup.__file__).with_name("system_prompts.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "b5da3ed8bc04ab59dbdb747930f7dbff847e868903fed8028f85ee1a4ac82fb4"


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("layout", [False, True])
def test_flux3_prompt_modes(edit, layout):
    clip = Mock()
    clip.is_dynamic.return_value = False
    clip.tokenize.return_value = {"tokens": []}
    clip.decode.return_value = ' A <lamp> on the desk. [{"id":"lamp","bbox":[9,9,950,970],"desc":"brass"}]' if layout else " A lamp. "
    images = {"image1": torch.ones(1, 64, 96, 3), "image0": torch.zeros(1, 64, 96, 3)} if edit else None
    row = {"id": "lamp", "desc": "light", "bbox": [15, 17, 900, 920]}
    if edit:
        row = {"id": "lamp", "from": "ref_image_0", "src_bbox": [0, 0, 200, 200], "tgt_bbox": row["bbox"], "desc": "light"}
    prompt = "A lamp" + (" " + json.dumps([row]) if layout else "")
    text, = Flux3PromptUpsampler.execute(clip, prompt, images=images).result
    args, kwargs = clip.tokenize.call_args
    expected = ("i2i" if edit else "t2i") + ("_bbox" if layout else "")
    assert kwargs["system_prompt"] == pup.system_prompts()[expected]
    assert kwargs["thinking"] is False
    assert ("Reference images follow" in args[0]) == edit
    assert ("LOCKED BOUNDING-BOX" in args[0]) == layout
    if edit:
        first, second = kwargs["images"]
        assert first.max() == 0 and second.min() == 1
    assert clip.generate.call_args.args == (clip.tokenize.return_value,)
    settings = clip.generate.call_args.kwargs
    assert not settings["do_sample"] and settings["max_length"] == 3584
    assert settings["presence_penalty"] == (0.0 if edit else 1.5)
    if layout:
        assert text == 'A <lamp> on the desk. ' + json.dumps([{**row, "desc": "brass"}])
    else:
        assert text == "A lamp."
    clip.clone.assert_not_called()


def test_flux3_dynamic_staging_uses_generation_dtype_on_a_clone(monkeypatch):
    clip = Mock()
    clip.is_dynamic.return_value = True
    clip.cond_stage_model.parameters.return_value = iter([torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))])
    clip.patcher.load_device = torch.device("cuda:1")
    clip.clone.return_value.decode.return_value = "A lamp."
    select_dtype = Mock(return_value=torch.bfloat16)
    monkeypatch.setattr("comfy.text_encoders.llama.generate_dtype", select_dtype)
    assert Flux3PromptUpsampler.execute(clip, "lamp").result == ("A lamp.",)
    select_dtype.assert_called_once_with(clip.patcher.load_device)
    clip.clone.return_value.patcher.set_model_compute_dtype.assert_called_once_with(torch.bfloat16)
    clip.patcher.set_model_compute_dtype.assert_not_called()


def test_flux3_quantized_vision_keeps_native_staging():
    from comfy.quant_ops import QuantizedTensor

    clip = Mock()
    clip.is_dynamic.return_value = True
    clip.cond_stage_model.parameters.return_value = iter([torch.ones(1), Mock(spec=QuantizedTensor)])
    clip.decode.return_value = "A lamp."
    images = {"image0": torch.zeros(1, 64, 64, 3)}
    assert Flux3PromptUpsampler.execute(clip, "lamp", images=images).result == ("A lamp.",)
    clip.clone.assert_not_called()
    clip.patcher.set_model_compute_dtype.assert_not_called()


def test_flux3_layout_preserves_locked_ids_and_quoted_brackets():
    from comfy.ldm.flux3.pup import bbox

    row = {"id": "obj_1", "bbox": [25, 20, 800, 700], "desc": "label [X]"}
    result = bbox.reconcile('A <tag> [{"id":"tag","bbox":[25,20,800,700],"desc":"[A]"}]', [row])
    assert result == 'A <obj_1> ' + json.dumps([{**row, "desc": "[A]"}])
    assert bbox.detect("sign [SALE]") is None
    invalid = [{"id": [], "bbox": row["bbox"]}, {"bbox": row["bbox"]}, None]
    assert bbox.reconcile("Label " + json.dumps(invalid), [row]) == "Label " + json.dumps([row])


@pytest.mark.parametrize("count, side", [(1, 1024), (2, 704), (3, 512)])
def test_flux3_reference_budget_and_transparency(count, side):
    rgba = torch.zeros(1088, 1088, 4)
    image = pup._prepare_image(rgba, count)
    assert image.shape == (1, side, side, 3)
    assert image.min() == 1


def test_flux3_reference_limits_include_batches():
    with pytest.raises(ValueError, match="ten reference"):
        Flux3PromptUpsampler.execute(Mock(), "test", images={"image0": torch.zeros(11, 32, 32, 3)})
    with pytest.raises(ValueError, match="aspect ratio"):
        pup.prepare("test", [torch.ones(1, 201, 3)])


def test_flux3_reference_overrides_preserve_custom_wiring():
    graph = {"1": {"class_type": "Flux3PromptUpsampler", "inputs": {"images.image0": ["2", 0]}},
             "2": {"class_type": "MyImageSource", "inputs": {}}}
    assert replace_images(graph, ["image.png"]) == graph


def test_flux3_empty_caption_is_an_error():
    clip = Mock()
    clip.is_dynamic.return_value = False
    clip.decode.return_value = " "
    with pytest.raises(RuntimeError, match="empty"):
        Flux3PromptUpsampler.execute(clip, "test")


@pytest.mark.parametrize("name, task", [("flux3-klein-t2i", "text-to-image"), ("flux3-klein-i2i", "image-edit"),
                                        ("flux3-prompt", "other")])
def test_flux3_packaged_graph(name, task):
    template, = [t for t in _templates_from_package() if t.template_id == name]
    _populate_supported_params([template])
    assert template.task == task and "prompt" in template.supported_params
    assert ("image" in template.supported_params) == (task != "text-to-image")
    example = _build_example_invocation(template)
    assert name in example and "--prompt" in example and "--cfg" not in example
    assert ("--image" in example) == (task == "image-edit")
    graph = json.loads(Path(resolve_template(name)).read_text(encoding="utf-8"))
    models = {key: model for _, key, model in workflow_model_references([graph])}
    upsampler = models['qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors']
    assert upsampler.size == 18819722392 and upsampler.revision == "09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51"
    assert len(models) == (1 if task == "other" else 4)
    assert all(model.size and model.revision for model in models.values())
    assert replace_prompt_text(graph, "hello")["2"]["inputs"]["prompt"] == "hello"
    images = ["one.png", "two.png"] if task != "text-to-image" else None
    result = _apply_overrides(graph, Configuration(prompt="hello", image=images))
    assert result["2"]["inputs"]["prompt"] == "hello"
    if task != "other":
        assert result["4"]["inputs"]["text"] == ["2", 0]
        assert result["8"]["inputs"]["steps"] == 16
    if images:
        with pytest.raises(ValueError, match="ten reference"):
            replace_images(graph, ["ref.png"] * 11)
        assert "images.image1" not in graph["2"]["inputs"]
        for i, filename in enumerate(images):
            key = f"images.image{i}"
            node, _ = result["2"]["inputs"][key]
            assert result[node]["inputs"]["image"] == filename
            if task == "image-edit":
                assert result["11"]["inputs"][key] == [node, 0]
