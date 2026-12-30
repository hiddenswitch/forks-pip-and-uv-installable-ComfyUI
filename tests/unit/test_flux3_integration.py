import torch

from comfy import model_detection, supported_models
from comfy.model_downloader import KNOWN_UNET_MODELS
from comfy.nodes.base_nodes import CLIPLoader
from comfy.text_encoders.flux import Flux3Qwen3VL, Flux3Tokenizer
from comfy.text_encoders.qwen_vl import process_qwen2vl_images


def test_flux3_detection_and_packaged_text_encoder():
    state = {
        'content_mode_blocks.image.0.attn_out.weight': torch.empty(256, 256, device='meta'),
        'single_stream_modulations.txt.lin.weight': torch.empty(768, 256, device='meta'),
        'txt_mode_blocks.0.qkv.weight': torch.empty(768, 256, device='meta'),
        'single_blocks.0.qkv.weight': torch.empty(768, 256, device='meta'),
        'ref_time_in.in_layer.weight': torch.empty(256, 256, device='meta'),
    }
    config = model_detection.detect_unet_config(state, '')
    assert config['image_model'] == 'flux3'
    assert config['flow_map'] and config['fused_qkv']
    assert config['num_heads'] == 2
    assert config['depth'] == config['depth_single_blocks'] == 1
    model = supported_models.Flux3(config)
    assert model.clip_target().tokenizer is Flux3Tokenizer
    assert model.get_model({}, device=torch.device('meta')).diffusion_model.flow_map
    assert 'flux3' in CLIPLoader.INPUT_TYPES()['required']['type'][0]


def test_flux3_int8_models_are_discoverable():
    files = {str(model): model for model in KNOWN_UNET_MODELS.data}
    assert files['flux3_image_klein_int8_convrot.safetensors'].repo_id == 'black-forest-labs/flux-3-image-klein-comfy'
    assert files['flux3_image_klein_int8_convrot.safetensors'].revision == '849a7a417c54120ac12f249da656b84ec05fd7eb'
    assert files['flux3_image_klein_sd_int8_convrot.safetensors'].repo_id == 'KoalaNation/FLUX-3-KLEIN-MODELS'
    assert files['flux3_image_klein_sd_int8_convrot.safetensors'].revision == 'f291e17070a0894d238901fcf2a9b7cd68193014'


def test_flux3_template_models_are_discoverable():
    from comfy.model_downloader import KNOWN_CLIP_MODELS
    files = {str(model): model for model in (*KNOWN_UNET_MODELS.data, *KNOWN_CLIP_MODELS.data)}
    for name in ('flux3_image_klein_base_int8_convrot.safetensors', 'flux3_image_klein_base_bf16.safetensors',
                 'flux3_image_klein_bf16.safetensors', 'flux3_image_klein_sd_bf16.safetensors',
                 'qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors',
                 'qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors'):
        assert files[name].repo_id == 'black-forest-labs/flux-3-image-klein-comfy'
        assert files[name].revision == '5c9b714851dc072b04a23ef6d2d36421f5ccb3a0'


def test_flux3_padding_counts_the_expanded_vision_grid():
    tokenizer = Flux3Tokenizer()
    images = [torch.zeros(1, 33, 31, 3), torch.zeros(1, 137, 519, 3)]
    for references in ([], images[:1], images):
        tokens = tokenizer.tokenize_with_weights("blue sky", images=references, return_word_ids=True)
        batch, = tokens[tokenizer.clip_name]
        assert sum(isinstance(t[0], dict) for t in batch) == len(references)
        patches = sum(process_qwen2vl_images(image, patch_size=16)[0].shape[0] // 4 for image in references)
        assert (len(batch) - len(references) + patches) % 80 == 0
        assert batch[-1] == (151643, 1.0, 0)
        assert sum(t[0] == 151643 for t in batch) < 80


def test_flux3_image_positions_and_deepstack_survive_right_padding():
    encoder = Flux3Qwen3VL.__new__(Flux3Qwen3VL)
    torch.nn.Module.__init__(encoder)
    encoder.model = lambda input_ids, **kwargs: kwargs
    mask = torch.tensor([[1] * 11 + [0, 0]])
    embeds = torch.zeros(1, 13, 8)
    layer = torch.ones(6, 8)
    info = [{"type": "image", "index": 2, "size": 6,
             "extra": {"grid": torch.tensor([[1, 4, 6]]), "deepstack": [layer]}}]
    result = encoder(None, attention_mask=mask, embeds=embeds, embeds_info=info)
    assert result["position_ids"].tolist() == [
        [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 1, 1],
        [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 1, 1],
        [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 1, 1],
    ]
    assert result["visual_pos_masks"].nonzero()[:, 1].tolist() == list(range(2, 8))
    assert result["deepstack_embeds"][0] is layer
    text = encoder(None, attention_mask=mask, embeds=embeds)
    assert text["position_ids"].tolist() == [list(range(11)) + [1, 1]]
    assert text["visual_pos_masks"] is None
