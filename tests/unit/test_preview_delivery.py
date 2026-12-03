from unittest.mock import Mock

import pytest
from PIL import Image

from comfy.cmd import latent_preview
from comfy.cli_args_types import LatentPreviewMethod
from comfy.execution_context import context_execute_prompt, current_execution_context
from comfy.latent_formats import SD15
from comfy_execution.progress import BinaryEventTypes, WebUIProgressHandler


@pytest.mark.parametrize("installed", [False, True])
def test_taesd_uses_local_decoder_or_falls_back(monkeypatch, installed):
    filename = "taesd_decoder.safetensors"
    monkeypatch.setattr(latent_preview.folder_paths, "get_filename_list", lambda folder: [filename] if installed else [])
    resolve = Mock(return_value=filename)
    monkeypatch.setattr(latent_preview, "get_or_download", resolve)
    decoder = Mock()
    monkeypatch.setattr(latent_preview, "TAESD", decoder)

    ctx = current_execution_context()
    with context_execute_prompt(ctx.server, "prompt", ctx.progress_registry, preview_method_override=LatentPreviewMethod.TAESD):
        previewer = latent_preview.get_previewer("cpu", SD15())

    if installed:
        resolve.assert_called_once_with("vae_approx", filename, latent_preview.KNOWN_APPROX_VAES)
        decoder.assert_called_once_with(None, filename, latent_channels=4)
        assert isinstance(previewer, latent_preview.TAESDPreviewerImpl)
    else:
        resolve.assert_not_called()
        assert isinstance(previewer, latent_preview.Latent2RGBPreviewer)


def test_legacy_client_receives_only_image_previews():
    server = Mock(client_id="client", sockets_metadata={})
    handler = WebUIProgressHandler(server)
    handler.set_registry(None)
    image = ("JPEG", Image.new("RGB", (2, 2)), 512)

    handler.update_handler("29", 1, 2, {}, "prompt", image)
    handler.update_handler("29", 2, 2, {}, "prompt", {"next_token": "ok"})

    server.send_sync.assert_called_once_with(BinaryEventTypes.UNENCODED_PREVIEW_IMAGE, image, "client")
