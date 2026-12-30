from comfy import model_downloader, model_variants
from comfy.cmd.list_models import _models_from_known, workflow_model_references


def test_pinned_variants_resolve_to_their_registered_loader():
    groups = (
        ("diffusion_models", model_variants.DIFFUSION_MODELS),
        ("clip", model_variants.TEXT_ENCODERS),
        ("checkpoints", model_variants.CHECKPOINTS),
    )
    expected = {str(model): (folder, model) for folder, entries in groups for model in entries}
    assert len({key.casefold() for key in expected}) == sum(len(entries) for _, entries in groups)
    prompt = {str(i): {"inputs": {"model": name}} for i, name in enumerate(expected)}
    assert {key: (folder, model) for folder, key, model in workflow_model_references([prompt])} == expected
    listed = {(item.folder, item.filename): item.uri for item in _models_from_known()}
    for name, (folder, model) in expected.items():
        assert model.size > 0 and len(model.revision) == 40
        assert listed[folder, name] == f"known://{folder}/{name}"
        assert model in model_downloader._get_known_models_for_folder_name(folder)
    assert expected["qwen_image_int8_convrot.safetensors"][1].repo_id == "appmana/Qwen-Image-INT8-ConvRot"
    assert expected["ace_music_v1_flash_bf16.safetensors"][0] == "checkpoints"
    assert expected["minimax_music3_text_encoder_fp16.safetensors"][0] == "clip"
    assert expected["acestep_v1.5_xl_base_int8_convrot.safetensors"][0] == "diffusion_models"


def test_renamed_models_resolve_without_shadowing_another_variant():
    names = [
        "MelBandRoformer_fp32.safetensors",
        "MelBandRoFormer/MelBandRoformer_fp16.safetensors",
        "flux3-image-klein-base-int8-convrot.safetensors",
        "flux3-image-klein-int8-convrot.safetensors",
        "flux3-image-klein-base-bf16.safetensors",
        "flux3-image-klein-bf16.safetensors",
        "dino_v3_vit_h_bf16.safetensors",
    ]
    prompt = {str(i): {"inputs": {"model": name}} for i, name in enumerate(names)}
    resolved = [(folder, str(model)) for folder, _, model in workflow_model_references([prompt])]
    assert resolved == [
        ("audio_encoders", names[0]),
        ("audio_encoders", "MelBandRoformer_fp16.safetensors"),
        ("diffusion_models", "flux3_image_klein_base_int8_convrot.safetensors"),
        ("diffusion_models", "flux3_image_klein_sd_int8_convrot.safetensors"),
        ("diffusion_models", "flux3_image_klein_base_bf16.safetensors"),
        ("diffusion_models", "flux3_image_klein_sd_bf16.safetensors"),
        ("clip_vision", "dino_v3_vit_h.safetensors"),
    ]
