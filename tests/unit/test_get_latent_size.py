import pytest
import torch

from comfy.component_model.executor_types import ExecutorToClientProgress
from comfy.execution_context import context_execute_prompt
from comfy.progress_types import ProgressRegistryStub
from comfy_api.latest import IO
from comfy_extras.nodes.nodes_images import GetLatentSize
from comfy_extras.nodes.nodes_audio import GetAudioLatentSize


class _RecordingServer(ExecutorToClientProgress):
    def __init__(self):
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None
        self.texts = []

    @property
    def receive_all_progress_notifications(self):
        return True

    def send_sync(self, event, data, sid=None):
        pass

    def send_progress_text(self, text, node_id, sid=None):
        self.texts.append((text, node_id))


@pytest.mark.parametrize("node_class,shape,expected,text", [
    (GetLatentSize, (2, 16, 3, 8, 12), (12, 8, 3, 2), "width: 12, height: 8\n frames: 3, batch size: 2"),
    (GetLatentSize, (2, 16, 8, 12), (12, 8, 1, 2), "width: 12, height: 8\n frames: 1, batch size: 2"),
    (GetAudioLatentSize, (2, 64, 2, 12), (12, 2, 2), "length: 12, audio channels: 2\n batch size: 2"),
    (GetAudioLatentSize, (2, 64, 12), (12, 1, 2), "length: 12, audio channels: 1\n batch size: 2"),
])
def test_get_latent_size_reports_to_execution_server(node_class, shape, expected, text):
    server = _RecordingServer()
    node = node_class.PREPARE_CLASS_CLONE({"hidden_inputs": {IO.Hidden.unique_id: "7"}})
    with context_execute_prompt(server, "prompt", ProgressRegistryStub()):
        out = node.execute({"samples": torch.zeros(shape)})
    assert out.result == expected
    assert server.texts == [(text, "7")]


@pytest.mark.parametrize("shape", [(2, 8, 12), (2, 8, 12, 3)])
def test_image_and_mask_size_reports_to_execution_server(shape):
    from comfy_extras.nodes.nodes_images import GetImageSize, ImageFlip
    from comfy_extras.nodes.nodes_morphology import Morphology

    image = torch.zeros(shape)
    image[:, 2, 3] = 1
    assert GetImageSize.execute(image).result == (12, 8, 2)
    server = _RecordingServer()
    node = GetImageSize.PREPARE_CLASS_CLONE({"hidden_inputs": {IO.Hidden.unique_id: "9"}})
    with context_execute_prompt(server, "prompt", ProgressRegistryStub()):
        assert node.execute(image).result == (12, 8, 2)
    assert server.texts == [("width: 12, height: 8\n batch size: 2", "9")]
    assert torch.equal(ImageFlip.execute(image, "x-axis: vertically").result[0], image.flip(1))
    expected = torch.zeros_like(image)
    expected[:, 1:4, 2:5] = 1
    torch.testing.assert_close(Morphology.execute(image, "dilate", 3).result[0].cpu(), expected)


def test_lanczos_single_column_preserves_rows_and_alpha():
    from comfy.utils import lanczos

    rgba = torch.zeros(1, 4, 4, 2)
    rgba[:, 0, :, 0] = 1
    rgba[:, 1, :, 1] = torch.linspace(0, 1, 4)
    rgba[:, 3, :, 1] = 1
    resized = lanczos(rgba, 1, 4)
    assert resized.shape == (1, 4, 4, 1)
    assert not resized[:, 0].any()
    assert resized[0, 1, -1, 0] > resized[0, 1, 0, 0]
