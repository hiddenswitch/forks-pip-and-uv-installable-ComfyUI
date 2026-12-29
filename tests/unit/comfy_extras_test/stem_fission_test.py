import pytest
import torch
from scipy.io import wavfile

from comfy.component_model.folder_path_types import FolderNames
from comfy.execution_context import context_folder_names_and_paths
from comfy.ldm.stem_fission.pipeline import StemSeparator
from comfy_extras.nodes.nodes_stem_fission import (
    RemixAudioStem,
    SaveAudioStems,
    SelectAudioStem,
    StemFissionSeparate,
)


class TestSeparator:
    stems = ("vocals", "drums")

    def separate(self, item, rate):
        assert rate == 48000
        stereo = item.expand(2, -1)
        return {"vocals": stereo * 0.75, "drums": stereo * 0.25}


@pytest.mark.parametrize("channels", [1, 2])
def test_batch_stems(tmp_path, channels):
    folders = FolderNames()
    folders.application_paths.output_directory = tmp_path
    waveform = torch.linspace(-2, 2, 2 * channels * 503).reshape(2, channels, 503)
    audio = {"waveform": waveform, "sample_rate": 48000}
    stems = StemFissionSeparate.execute(TestSeparator(), audio)[0]
    vocals, backing = SelectAudioStem.execute(stems, "vocals").result
    assert vocals["sample_rate"] == backing["sample_rate"] == 48000
    torch.testing.assert_close(vocals["waveform"] + backing["waveform"], waveform.expand(-1, 2, -1))
    with pytest.raises(ValueError, match="Available stems"):
        SelectAudioStem.execute(stems, "reverb")
    saver = SaveAudioStems.PREPARE_CLASS_CLONE({"hidden_inputs": {}})
    with context_folder_names_and_paths(folders):
        output = saver.execute(stems, "song", "wav")
    assert len(output.ui.as_dict()["audio"]) == 4
    for name, track in stems[2].items():
        files = sorted(tmp_path.glob(f"song_{name}*.wav"))
        assert len(files) == len(track)
        for path, expected in zip(files, track):
            rate, data = wavfile.read(path)
            assert rate == 48000
            assert torch.equal(torch.from_numpy(data.T), expected)


def test_invalid_model(monkeypatch):
    monkeypatch.setattr("comfy.utils.load_torch_file", lambda *args, **kwargs: ({}, {}))
    with pytest.raises(ValueError, match="converted Stem Fission"):
        StemSeparator.load("invalid.safetensors")
    monkeypatch.setattr(
        "comfy.utils.load_torch_file", lambda *args, **kwargs: ({}, {"stem_fission": "dereverb-v1-Large"})
    )
    with pytest.raises(ValueError, match="Unsupported target"):
        StemSeparator.load("dereverb.safetensors", target="drums")


def test_remix_preserves_unedited_samples():
    mix = torch.randn(2, 2, 1000)
    vocals = torch.randn_like(mix)
    stems = (mix, 1000, {"vocals": vocals})
    replacement = {"waveform": torch.ones(1, 1, 1000), "sample_rate": 1000}
    audio, changed = RemixAudioStem.execute(stems, "vocals", 0, 0.2, 0.8, 10, replacement).result
    result = audio["waveform"]
    assert torch.equal(result[..., :201], mix[..., :201])
    assert torch.equal(result[..., 799:], mix[..., 799:])
    torch.testing.assert_close(result[..., 210:790], (mix + 1 - vocals)[..., 210:790])
    muted = RemixAudioStem.execute(changed, "vocals", -96, 0, 0, 0)[0]
    torch.testing.assert_close(muted["waveform"], mix - vocals)
    assert torch.equal(mix, RemixAudioStem.execute(stems, "vocals", 0, 0, 0, 0)[0]["waveform"])
    with pytest.raises(ValueError, match="sample rate"):
        RemixAudioStem.execute(stems, "vocals", 0, 0, 0, 0, {**replacement, "sample_rate": 8000})


def test_chunk_overlap_and_embedded_progress(monkeypatch):
    from types import SimpleNamespace

    from comfy.distributed.server_stub import ServerStub
    from comfy.execution_context import context_execute_node, context_execute_prompt
    from comfy.ldm.stem_fission.pipeline import CHUNK_LENGTH, SAMPLE_RATE
    from comfy.progress_types import ProgressRegistryStub

    events = []
    server = ServerStub()
    server.send_sync = lambda event, data, sid: events.append((event, data))
    separator = StemSeparator(None, {("vocals",): None}, ("vocals", "other"), residual="other")
    separator.patchers = [SimpleNamespace(load_device=torch.device("cpu"))]
    reservations = []
    monkeypatch.setattr(
        "comfy.model_management.load_models_gpu", lambda patchers, memory_required: reservations.append(memory_required)
    )
    separator._separate_chunk = lambda chunk: chunk.unsqueeze(0) * 0.5
    audio = {"waveform": torch.rand(1, 1, CHUNK_LENGTH + 1), "sample_rate": SAMPLE_RATE}
    with context_execute_prompt(server, "test", ProgressRegistryStub()), context_execute_node("7"):
        stems = StemFissionSeparate.execute(separator, audio)[0]
    assert reservations == [4 * 1024**3]
    assert events[-1] == ("progress", {"node": "7", "prompt_id": "test", "value": 4, "max": 4})
    for track in stems[2].values():
        torch.testing.assert_close(track, audio["waveform"].expand(-1, 2, -1) / 2)
