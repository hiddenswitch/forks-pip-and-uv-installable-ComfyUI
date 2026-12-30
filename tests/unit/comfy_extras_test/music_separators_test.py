from dataclasses import replace

import pytest
import torch
from safetensors.torch import save_file

from comfy.component_model.folder_path_types import FolderNames
from comfy.execution_context import context_folder_names_and_paths
from comfy.ldm.audio import basic_pitch, beat_this, muscriptor
from comfy.ldm.audio.apollo import Apollo
from comfy.ldm.deformer import model as df
from comfy.ldm.deformer import pipeline as dp
from comfy.ldm.heartmula import codec, cover, flow, generator
from comfy.ldm.htdemucs import pipeline as hp
from comfy.ldm.htdemucs.model import HTDemucs
from comfy.ldm.roformer import pipeline as rp
from comfy.ldm.roformer.model import RoFormer
from comfy.ldm.stem_fission import pipeline as sf
from comfy.ldm.stem_fission.encoder import AudioEncoder, EncoderConfig
from comfy.ldm.stem_fission.separator import Separator, SeparatorConfig
from comfy.midi import encode_midi, variable_length
from comfy_extras.nodes import nodes_apollo, nodes_beats, nodes_heartmula, nodes_midi
from comfy_extras.nodes.nodes_stem_fission import (
    DeFormerLoader,
    HTDemucsLoader,
    RoFormerSeparatorLoader,
    SelectAudioStem,
    StemFissionSeparate,
)


def weights(module, prefix=""):
    rng = torch.Generator(device="cpu").manual_seed(7)
    return {
        prefix + k: torch.randn(t.shape, generator=rng, device="cpu") * 0.04 for k, t in module.state_dict().items()
    }


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(dp.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dp.model_management, "unet_offload_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(dp.model_management, "should_use_bf16", lambda device: False)
    monkeypatch.setattr(dp.model_management, "load_models_gpu", lambda patchers, memory_required=0: None)


@torch.inference_mode()
def test_deformer_selective_decode(tmp_path, monkeypatch, cpu):
    config = ((4, 8, 16), 16, 1)
    monkeypatch.setitem(df.VARIANTS, "test", config)
    monkeypatch.setattr(dp, "SEGMENT", 8192)
    model = df.DeFormer(*config)
    path = tmp_path / "deformer_test.safetensors"
    save_file(weights(model), path, metadata={"deformer": "test"})
    folders = FolderNames()
    folders["audio_encoders"] = ([str(tmp_path)], {".safetensors"})
    with context_folder_names_and_paths(folders):
        assert DeFormerLoader.define_schema().node_id == "DeFormerLoader"
        all_stems = DeFormerLoader.execute(path.name, "all", "default")[0]
        guitar = DeFormerLoader.execute(path.name, "ac_guitar", "float32")[0]
    song = torch.linspace(-0.2, 0.2, 10500).view(1, 1, -1)
    audio = {"waveform": song, "sample_rate": 48000}
    separated = StemFissionSeparate.execute(all_stems, audio)[0]
    assert tuple(separated[2]) == df.SOURCES
    isolated, rest = SelectAudioStem.execute(separated, "ac_guitar").result
    torch.testing.assert_close(isolated["waveform"] + rest["waveform"], song.expand(-1, 2, -1))
    selected = guitar.separate(song[0], 48000)
    assert tuple(selected) == ("ac_guitar",)
    torch.testing.assert_close(selected["ac_guitar"], isolated["waveform"][0])
    assert torch.isfinite(selected["ac_guitar"]).all()
    assert guitar.separate(song[0, :, :501], 44100)["ac_guitar"].shape == (2, 501)
    with pytest.raises(ValueError, match="mono or stereo"):
        guitar.separate(torch.zeros(3, 20), 44100)
    with pytest.raises(ValueError, match="Stem Fission"):
        sf.StemSeparator.load(str(path))


@pytest.mark.parametrize("variant", ["v1-Small", "v1-Large", "dereverb-v1-Large"])
@torch.inference_mode()
def test_fission_networks(tmp_path, monkeypatch, cpu, variant):
    spec = sf.MODELS[variant]
    encoder = EncoderConfig(dim=128, depth=2, heads=2, loudest_channel=spec.encoder.loudest_channel)
    separator = SeparatorConfig(
        stems=spec.separator.stems,
        dim=64,
        heads=1,
        bands=4,
        spectral_dim=16,
        spectral_heads=2,
        feature_layers=3,
        refinement_passes=spec.separator.refinement_passes,
        strides=(1, 2, 1),
        conv_kernel=3,
        value_gain=True,
        band_bias=True,
    )
    monkeypatch.setitem(sf.MODELS, variant, replace(spec, encoder=encoder, separator=separator))
    monkeypatch.setattr(sf, "CHUNK_LENGTH", 8820)
    state = weights(AudioEncoder(encoder), "encoder.")
    for names in spec.separator_weights:
        state.update(weights(Separator(separator), f"separator.{names[0]}."))
    path = str(tmp_path / "test.safetensors")
    save_file(state, path, metadata={"stem_fission": variant})
    full = sf.StemSeparator.load(path, quality="high")
    mix = torch.linspace(-0.3, 0.3, 9601).view(1, -1)
    tracks = full.separate(mix, 48000)
    assert tuple(tracks) == spec.stems
    assert all(t.shape == (2, 9601) and torch.isfinite(t).all() for t in tracks.values())
    if spec.residual:
        torch.testing.assert_close(sum(tracks.values()), mix.expand(2, -1))
    vocals = sf.StemSeparator.load(path, target="vocals", quality="high")
    assert len(vocals.patchers) == 2
    torch.testing.assert_close(vocals.separate(mix, 48000)["vocals"], tracks["vocals"])


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_melband_direct_exports(tmp_path, monkeypatch, cpu, precision):
    def tiny(mel, outputs):
        return RoFormer(mel, outputs, width=8, depth=1, heads=1)

    monkeypatch.setattr(rp, "RoFormer", tiny)
    path = tmp_path / f"MelBandRoformer_{precision}.safetensors"
    state = weights(tiny(True, 1))
    if precision == "fp16":
        state = {name: tensor.half() for name, tensor in state.items()}
    save_file(state, path)
    model = rp.RoFormerSeparator.load(str(path), 2)
    assert model.stems == ("vocals", "instrumental")


@pytest.mark.parametrize("mel,count", [(False, 1), (True, 2)])
@torch.inference_mode()
def test_roformer_windows(tmp_path, monkeypatch, cpu, mel, count):
    def tiny(mel, outputs):
        return RoFormer(mel, outputs, width=8, depth=1, heads=1)

    monkeypatch.setattr(rp, "RoFormer", tiny)
    monkeypatch.setattr(rp, "RATE", 4096)
    outputs = ("vocals", "instrumental")
    monkeypatch.setitem(
        rp.PRESETS,
        "test",
        (mel, 1, outputs[:count], "instrumental" if count == 1 else None),
    )
    path = tmp_path / "roformer_test.safetensors"
    save_file(weights(tiny(mel, count)), path, metadata={"roformer": "test"})
    folders = FolderNames()
    folders["audio_encoders"] = ([str(tmp_path)], {".safetensors"})
    with context_folder_names_and_paths(folders):
        assert RoFormerSeparatorLoader.define_schema().node_id == "RoFormerSeparatorLoader"
        model = RoFormerSeparatorLoader.execute(path.name, "2")[0]
    source = torch.linspace(-0.5, 0.5, 5901)[None]
    tracks = model.separate(source, 48000)
    assert tuple(tracks) == outputs
    for track in tracks.values():
        assert track.shape == (2, source.numel())
        assert torch.isfinite(track).all() and track.any()
    if count == 1:
        torch.testing.assert_close(sum(tracks.values()), source.expand(2, -1))
    with pytest.raises(ValueError, match="mono or stereo"):
        model.separate(source.expand(3, -1), 48000)


@torch.inference_mode()
def test_demucs_fine_tunes(tmp_path, monkeypatch, cpu):
    monkeypatch.setattr(hp, "SEGMENT", 8192)
    monkeypatch.setattr(hp, "HTDemucs", lambda n: HTDemucs(n, base=8, width=32, depth=2))
    path = tmp_path / "htdemucs_ft.safetensors"
    state = {}
    for i in range(4):
        state.update(weights(hp.HTDemucs(4), f"{i}."))
        state[f"{i}.tdecoder.3.conv_tr.bias"] += i
    save_file(state, path, metadata={"htdemucs": "htdemucs_ft"})
    folders = FolderNames()
    folders["audio_encoders"] = ([str(tmp_path)], {".safetensors"})
    with context_folder_names_and_paths(folders):
        assert HTDemucsLoader.define_schema().node_id == "HTDemucsLoader"
        model = HTDemucsLoader.execute(path.name, "all")[0]
        voice = HTDemucsLoader.execute(path.name, "vocals")[0]
        with pytest.raises(ValueError, match="Expected one"):
            HTDemucsLoader.execute(path.name, "piano")
    mix = torch.linspace(-0.2, 0.2, 8192).expand(2, -1)
    tracks = model.separate(mix, 44100)
    assert tuple(tracks) == hp.STEMS[:4]
    for i, name in enumerate(tracks):
        ref = model.models[i].predict(mix[None])
        torch.testing.assert_close(tracks[name], ref[0, i])
    torch.testing.assert_close(voice.separate(mix, 44100)["vocals"], tracks["vocals"])


@torch.inference_mode()
def test_demucs_six_sources():
    model = HTDemucs(6, base=8, depth=2)
    model.load_state_dict(weights(model))
    result = model(torch.ones(1, 2, 8973))
    assert result.shape == (1, 6, 2, 8973)
    assert torch.isfinite(result).all()


@torch.inference_mode()
def test_apollo_restore(tmp_path, monkeypatch, cpu):
    monkeypatch.setattr(nodes_apollo, "Apollo", lambda: Apollo(width=16, depth=1))
    path = tmp_path / "apollo.safetensors"
    save_file(weights(nodes_apollo.Apollo()), path, metadata={"apollo": "v1"})
    folders = FolderNames()
    folders["audio_encoders"] = ([str(tmp_path)], {".safetensors"})
    with context_folder_names_and_paths(folders):
        assert nodes_apollo.ApolloLoader.define_schema().node_id == "ApolloLoader"
        model = nodes_apollo.ApolloLoader.execute(path.name)[0]
    restore = nodes_apollo.ApolloRestore.execute
    wave = torch.linspace(-0.2, 0.2, 9300).view(2, 1, -1)
    song = {"waveform": wave, "sample_rate": 48000}
    assert restore(model, song, 0, 2)[0] is song
    full = restore(model, song, 1, 2)[0]
    assert full["sample_rate"] == 48000
    assert full["waveform"].shape == wave.shape
    assert torch.isfinite(full["waveform"]).all()
    assert not torch.equal(full["waveform"], wave)
    half = restore(model, song, 0.5, 2)[0]
    torch.testing.assert_close(half["waveform"], (wave + full["waveform"]) / 2)
    with pytest.raises(ValueError, match="Invalid Apollo"):
        restore(model, song, 1.1, 2)


@torch.inference_mode()
def test_sam_audio_windows_and_prompt(tmp_path, monkeypatch, cpu):
    from tokenizers import Tokenizer, models
    from comfy.ldm.sam_audio import pipeline as sam
    from comfy_extras.nodes.nodes_sam_audio import SAMAudioExtract, SAMAudioLoader

    class Codec(torch.nn.Module):
        def encode(self, x):
            return x[..., :: sam.HOP].expand(-1, 128, -1)

        def decode(self, x, message):
            return x[:, :1].repeat_interleave(sam.HOP, -1)

    class Text(torch.nn.Module):
        def __init__(self, *args):
            super().__init__()

        def forward(self, ids, mask):
            return (ids.float().unsqueeze(-1).expand(-1, -1, 768), None)

    monkeypatch.setattr(sam, "T5", Text)
    monkeypatch.setattr(sam, "Codec", Codec)
    monkeypatch.setitem(sam.VARIANTS, "tiny", (128, 1))
    tokenizer = Tokenizer(models.WordLevel({"vocals": 0, "piano": 1}))
    data = weights(sam.Separator(128, 1))
    path = tmp_path / "sam-audio-test.safetensors"
    save_file(data, path, metadata={"sam_audio": "tiny", "tokenizer": tokenizer.to_str()})
    folders = FolderNames()
    folders["audio_encoders"] = ([str(tmp_path)], {".safetensors"})
    with context_folder_names_and_paths(folders):
        assert SAMAudioLoader.define_schema().node_id == "SAMAudioLoader"
        model = SAMAudioLoader.execute(path.name)[0]
    mix = {"waveform": torch.linspace(-0.3, 0.3, 22103).reshape(1, 1, -1), "sample_rate": 8000}

    def run(prompt):
        return SAMAudioExtract.execute(model, mix, prompt, "+ 0 1\n- 1 2", 74, 2, 2).result

    target, residual, backing = run("vocals")
    assert target["sample_rate"] == residual["sample_rate"] == 8000
    assert torch.isfinite(residual["waveform"]).all()
    torch.testing.assert_close(target["waveform"] + backing["waveform"], mix["waveform"])
    torch.testing.assert_close(target["waveform"], run("vocals")[0]["waveform"])
    assert not torch.equal(target["waveform"], run("piano")[0]["waveform"])
    for bad in ("+ 1 1", "- 1 0", "yes 2 3", "+ 4 5", "+ 0 inf"):
        with pytest.raises(ValueError):
            sam.parse_anchors(bad, 70)


@torch.inference_mode()
def test_sam_codec_blocks():
    from comfy.ldm.sam_audio.codec import Down, Up

    up = Up(96, 2, 2)
    down = Down(96, 2)
    for model in (up, down):
        model.load_state_dict(weights(model))
    x = torch.randn(1, 96, 128)
    assert up(down(x)).shape == x.shape
    mark = torch.randn(1, 32, 128)
    assert up.synthesize_mark(up.analyze_mark(mark)).shape == mark.shape


def test_beat_grid():
    scores = torch.full((2, 251), -2.0)
    assert beat_this.grid(scores, 48000, 240000)["beats"] == []
    scores[0, ::25] = 1
    scores[1, 1::100] = 2
    analysis = beat_this.grid(scores, 48000, 240000)
    assert analysis["bpm"] == 120 and analysis["beats_per_bar"] == 4
    assert analysis["downbeats"] == [0, 96000, 192000]
    clicks = nodes_beats.MusicClickTrack.execute(analysis)[0]
    assert clicks["waveform"].shape == (1, 1, 240000)
    assert clicks["waveform"][..., 1].item() > clicks["waveform"][..., 24001].item() > 0
    cut = nodes_beats.MusicBeatSlice.execute(clicks, analysis, "bar", 2, 1)[0]
    assert torch.equal(cut["waveform"], clicks["waveform"][..., 96000:192000])
    with pytest.raises(ValueError, match="boundary"):
        nodes_beats.MusicBeatSlice.execute(clicks, analysis, "bar", 3, 1)
    with pytest.raises(ValueError, match="aligned"):
        nodes_beats.MusicBeatSlice.execute(cut, analysis, "beat", 1, 1)


@torch.inference_mode()
def test_beat_tracking(tmp_path, monkeypatch, cpu):
    factory = beat_this.BeatThis
    monkeypatch.setattr(beat_this, "BeatThis", lambda: factory(64, 1))
    monkeypatch.setattr(beat_this, "CONTEXT", 30)
    state = weights(beat_this.BeatThis())
    for key, value in state.items():
        if key.endswith("running_var"):
            value.fill_(1)
        if key.endswith("num_batches_tracked"):
            state[key] = value.long()
    path = tmp_path / "beat_this_final1.safetensors"
    save_file(state, path, metadata={"beat_this": "final1"})
    tracker = beat_this.BeatTracker.load(str(path))
    norm = tracker.patcher.model.frontend.stem.bn1d
    assert norm.comfy_cast_weights
    reference = torch.nn.BatchNorm1d(128).eval()
    reference.load_state_dict(norm.state_dict())
    x = torch.randn(2, 128, 30)
    torch.testing.assert_close(norm(x.unsqueeze(2)).squeeze(2), reference(x))
    prediction = tracker.predict(torch.zeros(22050))
    assert prediction.shape == (2, 51) and torch.isfinite(prediction).all()
    audio = {"sample_rate": 44100, "waveform": torch.zeros(1, 2, 44100)}
    result = nodes_beats.DetectMusicBeats.execute(tracker, audio)
    assert result[0]["samples"] == 44100
    with pytest.raises(ValueError, match="one recording"):
        nodes_beats.DetectMusicBeats.execute(tracker, dict(audio, waveform=torch.zeros(2, 1, 44100)))


def test_basic_pitch_notes():
    onsets = torch.zeros(64, 88)
    frames = torch.zeros_like(onsets)
    contours = torch.zeros(64, 264)
    assert basic_pitch.decode((onsets, frames, contours), 22050) == []
    onsets[3, 39] = 0.9
    frames[3:30, 39] = 0.75
    contours[3:17, 117] = 1
    contours[17:30, 118] = 1
    notes = basic_pitch.decode((onsets, frames, contours), 22050)
    assert notes == [dict(start=768, end=30 * 256, pitch=60, velocity=95, bends=[[768, 0.0], [17 * 256, 33.3333]])]
    assert basic_pitch.decode((onsets, frames, contours), 22050, minimum_ms=500) == []


@torch.inference_mode()
def test_pitch_checkpoint(tmp_path, cpu):
    state = weights(basic_pitch.BasicPitch())
    path = tmp_path / "basic_pitch.safetensors"
    save_file(state, path, metadata={"basic_pitch": "icassp_2022"})
    tracker = basic_pitch.Transcriber(str(path))
    audio = {"waveform": torch.zeros(1, 2, 44100), "sample_rate": 44100}
    result = nodes_midi.BasicPitchTranscribe.execute(tracker, audio, 5, 120, 0.99, 0.99, 127.7)[0]
    assert result == dict(sample_rate=44100, samples=44100, bpm=120, program=5, notes=[])


def test_midi_polyphony():
    score = dict(
        sample_rate=48000,
        samples=48000,
        bpm=120,
        program=0,
        notes=[dict(start=0, end=24000, pitch=60 + i, velocity=80, bends=[[12000, 100]]) for i in range(2)],
    )
    data = encode_midi(score)
    assert data.startswith(b"MThd") and int.from_bytes(data[18:22], "big") == len(data) - 22
    assert bytes([144, 60, 80]) in data and bytes([145, 61, 80]) in data
    assert data.endswith(b"\xff\x2f\x00")
    assert variable_length(128) == bytes([129, 0])
    score["notes"] *= 8
    with pytest.raises(ValueError, match="15 simultaneous"):
        encode_midi(score)
    assert encode_midi(score, False).startswith(b"MThd")


def test_muscriptor_multitrack_ties():
    performance = muscriptor.Performance(48000, 480000, 120)
    performance.consume([1134, 103, 1168, 1133, 1040, 1301], 0)
    assert performance.ties() == [1168, 1040, 1134]
    performance.consume([*performance.ties(), 53, 1132, 1040], 1)
    score = performance.finish()
    assert score["notes"] == [
        dict(start=48000, end=264000, pitch=36, velocity=100, program=33),
        dict(start=48000, end=48480, pitch=36, velocity=100, program=128),
    ]
    data = encode_midi(score)
    assert data[8:12] == bytes([0, 1, 0, 3])
    assert data.count(b"MTrk") == 3
    assert bytes([153, 36, 100]) in data and bytes([192, 33]) in data


@torch.inference_mode()
def test_muscriptor_cache():
    model = muscriptor.TokenDecoder(64, 2)
    model.load_state_dict(weights(model))
    prefix = torch.zeros(1, 3, 64)
    positions = torch.ones(1, 7, 64)
    cache = torch.empty(2, 2, 1, 7, 1, 64)
    tokens = torch.tensor([[1395, 1134]])
    full = model(tokens, prefix, positions, cache, 0)
    cache.fill_(torch.nan)
    model(tokens[:, :1], prefix, positions, cache, 0)
    incremental = model(tokens[:, 1:], prefix, positions, cache, 4)
    torch.testing.assert_close(full, incremental)
    assert len(model.generate(prefix, [], limit=3)) <= 3


@torch.inference_mode()
def test_heart_cached_attention():
    model = generator.Transformer(2, 4, 2, width=64, hidden=128)
    model.load_state_dict(weights(model))
    prompt = torch.linspace(-1, 1, 2 * 5 * 64).reshape(2, 5, 64)
    cache = model.buffers_for(prompt, 5)
    full = model(prompt, 0, cache)
    cache[0].fill_(torch.nan)
    model(prompt[:, :4], 0, cache)
    streamed = model(prompt[:, 4:], 4, cache)
    torch.testing.assert_close(full, streamed)
    logits = torch.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, 3.0]])
    assert generator.choose(logits, 2.0, 1, 1.0, torch.Generator()).item() == 1


@torch.inference_mode()
def test_heart_flow():
    estimator = flow.Estimator(width=48, depths=(1, 1))
    estimator.load_state_dict(weights(estimator))
    x = estimator(torch.ones(2, 16, 1024), torch.tensor([0.0, 0.5]))
    assert x.shape == (2, 16, 256)
    assert torch.isfinite(x).all() and not torch.equal(x[0], x[1])


@torch.inference_mode()
def test_heart_codec_overlap(cpu):
    class Dummy:
        load_device = torch.device("cpu")

        def model(self, codes, noise, prev, steps, guidance):
            if prev is not None:
                assert prev.shape == (1, 104, 256)
            return codes[0, 0].float().expand_as(noise)

    class Decoder:
        load_device = torch.device("cpu")

        def model(self, frame):
            return frame[0, 0, 0].expand(2, codec.WINDOW * codec.SAMPLES).clone()

    model = object.__new__(codec.HeartCodec)
    model.flow = Dummy()
    model.decoder = Decoder()
    codes = torch.arange(400).expand(8, -1)
    y = model.decode(codes, 42, 10, 1.25)
    assert y.shape == (2, 400 * 3840)
    assert y[0, 320 * 3840] == 0 and y[0, -1] == 320
    assert y[0, 346 * 3840].item() == pytest.approx(160, abs=0.001)
    with pytest.raises(ValueError, match="eight"):
        model.decode(codes[:7], 42, 10, 1.25)


def test_music_score_import():
    score = nodes_midi.MidiFromJson.execute(
        '{"sample_rate":48000,"samples":24000,"program":0,"bpm":120,"notes":[{"start":0,"end":24000,"pitch":60,"velocity":100}]}'
    )[0]
    notes, drums, chords = cover.lead_sheet(score, 0, 128, 1)
    assert notes.shape == (4, 256)
    assert notes[0, 120] == 1 and notes[1:, 121].sum() == 3
    assert drums.sum() == chords.sum() == 0
    with pytest.raises(ValueError, match="No notes"):
        cover.lead_sheet(score, 1, 128, -1)
    with pytest.raises(ValueError, match="distinct MIDI"):
        nodes_heartmula.MuLaCoverGenerate.execute(None, score, 0, 0, 128, "pop", "line", 42, 5, 1.5, 10, 1)
    with pytest.raises(ValueError, match="end"):
        nodes_midi.MidiFromJson.execute(
            '{"sample_rate":44100,"samples":100,"program":0,"bpm":120,"notes":[{"start":20,"end":20}]}'
        )


@torch.inference_mode()
def test_cover_cross_attention_offset():
    model = cover.Cross(48, 4)
    model.load_state_dict(weights(model))
    x = torch.randn(2, 6, 48)
    context = model.prepare(torch.randn(2, 5, 48), 6)
    torch.testing.assert_close(model(x[:, 5:], 5, context), model(x, 0, context)[:, 5:])


def test_score_roles():
    score = dict(
        sample_rate=48000,
        samples=48000,
        bpm=120,
        program=0,
        notes=[dict(start=6000, end=18000, program=1, pitch=64), dict(start=0, end=6000, program=128, pitch=38)],
    )
    notes, drums, chords = cover.lead_sheet(score, 0, 128, 1)
    assert notes.sum() == 0 and drums[0, 38] == 1 and chords[:, 4].sum() == 2


def test_audio_model_retains_checkpoint_mapping(monkeypatch):
    from comfy import memory_management, storage
    from comfy.ldm.audio.managed import managed

    state = torch.nn.Linear(4, 8).state_dict()
    memory_management.mark_file_backed(state["weight"])
    monkeypatch.setattr(storage, "state_dict_fast_disk", lambda values: values is state)
    with torch.device("meta"):
        network = torch.nn.Linear(4, 8)
    patcher = managed(network, state)
    assert patcher.fast_disk
    assert network._comfy_file_backing["weight"].data_ptr() == state["weight"].data_ptr()
    assert "bias" not in network._comfy_file_backing
