import pytest
import torch

from comfy_extras.nodes.nodes_audio import (
    AudioAdjustVolume,
    AudioConcat,
    AudioMerge,
    JoinAudioChannels,
    SplitAudioChannels,
    TrimAudioDuration,
)


def mono(samples, rate=16000):
    return {"waveform": torch.tensor(samples, dtype=torch.float32)[None, None, :], "sample_rate": rate}


@pytest.mark.parametrize("start,duration,expected", [
    (0.0016, 0.003, [2, 3, 4]),
    (-0.003, 0.1, [5, 6, 7]),
    (-1, 0.002, [0, 1]),
])
def test_trim_in_seconds(start, duration, expected):
    out, = TrimAudioDuration.execute(mono(range(8), 1000), start, duration).result
    assert out["sample_rate"] == 1000
    torch.testing.assert_close(out["waveform"], mono(expected)["waveform"])


@pytest.mark.parametrize("start,duration", [(1, 1), (0, 0), (0, 0.00001)])
def test_trim_rejects_empty_interval(start, duration):
    with pytest.raises(ValueError, match="Start time"):
        TrimAudioDuration.execute(mono([1]), start, duration)


def test_stereo_round_trip_preserves_batches_and_channel_order():
    waveform = torch.arange(24, dtype=torch.float32).reshape(2, 2, 6) / 24
    left, right = SplitAudioChannels.execute({"waveform": waveform, "sample_rate": 48000}).result
    torch.testing.assert_close(left["waveform"], waveform[:, :1])
    torch.testing.assert_close(right["waveform"], waveform[:, 1:])
    stereo, = JoinAudioChannels.execute(left, right).result
    assert left["sample_rate"] == right["sample_rate"] == stereo["sample_rate"] == 48000
    torch.testing.assert_close(stereo["waveform"], waveform)


def test_channel_count_validation():
    clip = mono([0.25])
    with pytest.raises(ValueError, match="stereo"):
        SplitAudioChannels.execute(clip)
    stereo, = JoinAudioChannels.execute(clip, clip).result
    with pytest.raises(ValueError, match="mono"):
        JoinAudioChannels.execute(clip, stereo)


@pytest.mark.parametrize("low_channel", [0, 1])
def test_join_resamples_before_trimming_to_shorter_clip(low_channel):
    low = mono([0] * 40 + [1] + [0] * 39, 8000)
    high = mono([0.25] * 150)
    channels = (low, high) if low_channel == 0 else (high, low)
    out, = JoinAudioChannels.execute(*channels).result
    assert out["sample_rate"] == 16000
    assert out["waveform"].shape == (1, 2, 150)
    assert out["waveform"][0, low_channel].argmax().item() == 80
    torch.testing.assert_close(out["waveform"][:, 1 - low_channel], high["waveform"][:, 0])


def test_mixed_rate_edits_align_impulses_in_time():
    low = mono([0] * 40 + [0.5] + [0] * 39, 8000)
    high = mono([0] * 80 + [0.5] + [0] * 79)
    merged, = AudioMerge.execute(high, low, "add").result
    stereo, = JoinAudioChannels.execute(high, high).result
    joined, = AudioConcat.execute(low, stereo, "after").result
    assert merged["sample_rate"] == joined["sample_rate"] == 16000
    assert merged["waveform"].shape == (1, 1, 160)
    assert merged["waveform"][0, 0, 80].item() == pytest.approx(1, abs=0.01)
    assert joined["waveform"].shape == (1, 2, 320)
    torch.testing.assert_close(joined["waveform"][:, 0], joined["waveform"][:, 1])
    assert joined["waveform"][0, 0, :160].argmax().item() == 80
    torch.testing.assert_close(joined["waveform"][:, :1, 160:], high["waveform"])


@pytest.mark.parametrize("direction", ["before", "after"])
def test_concat_preserves_stereo_and_duplicates_mono(direction):
    stereo, = JoinAudioChannels.execute(mono([0.5]), mono([-0.5])).result
    out, = AudioConcat.execute(stereo, mono([0.25, 0]), direction).result
    expected = torch.tensor([[[0.5, 0.25, 0], [-0.5, 0.25, 0]]])
    if direction == "before":
        expected = expected.roll(-1, dims=-1)
    torch.testing.assert_close(out["waveform"], expected)
    assert out["sample_rate"] == 16000


@pytest.mark.parametrize("method,expected", [
    ("add", [0.75, -0.25]),
    ("subtract", [0.25, -0.25]),
    ("multiply", [0.125, 0]),
    ("mean", [0.375, -0.125]),
])
def test_merge_pads_shorter_second_clip(method, expected):
    out, = AudioMerge.execute(mono([0.5, -0.25]), mono([0.25]), method).result
    torch.testing.assert_close(out["waveform"], mono(expected)["waveform"])
    assert out["sample_rate"] == 16000


def test_merge_trims_then_normalizes_by_absolute_peak():
    out, = AudioMerge.execute(mono([-1, 0.5]), mono([-1, 0.5, 0.75]), "add").result
    torch.testing.assert_close(out["waveform"], mono([-1, 0.5])["waveform"])


@pytest.mark.parametrize("db,factor", [(-20, 0.1), (0, 1), (20, 10)])
def test_volume_uses_decibels(db, factor):
    clip = mono([-0.05, 0, 0.025])
    original = clip["waveform"].clone()
    out, = AudioAdjustVolume.execute(clip, db).result
    torch.testing.assert_close(out["waveform"], original * factor)
    torch.testing.assert_close(clip["waveform"], original)
    assert out["sample_rate"] == clip["sample_rate"]


@pytest.mark.parametrize("node,options", [
    (JoinAudioChannels, ()), (AudioConcat, ("after",)), (AudioMerge, ("add",)),
])
def test_missing_clips_pass_through(node, options):
    clip = mono([0.125])
    assert node.execute(None, None, *options).result[0] is None
    assert node.execute(clip, None, *options).result[0] is clip
    assert node.execute(None, clip, *options).result[0] is clip


def test_missing_and_empty_unary_inputs():
    assert SplitAudioChannels.execute(None).result == (None, None)
    assert AudioAdjustVolume.execute(None, 1).result[0] is None
    assert TrimAudioDuration.execute(None, 0, 1).result[0] is None
    empty = mono([])
    assert TrimAudioDuration.execute(empty, 0, 1).result[0] is empty


def test_invalid_edit_options():
    clip = mono([0])
    with pytest.raises(ValueError, match="Invalid direction"):
        AudioConcat.execute(clip, clip, "sideways")
    with pytest.raises(ValueError, match="Invalid merge method"):
        AudioMerge.execute(clip, clip, "unknown")


@pytest.mark.parametrize("empty_rate", [16000, 8000])
@pytest.mark.parametrize("node,options,channels,length", [
    (JoinAudioChannels, (), 2, 0),
    (AudioConcat, ("after",), 2, 2),
    (AudioMerge, ("add",), 1, 2),
])
def test_empty_clip_keeps_zero_duration_across_sample_rates(node, options, channels, length, empty_rate):
    clip = mono([0.125, -0.5])
    out, = node.execute(clip, mono([], empty_rate), *options).result
    assert out["sample_rate"] == 16000
    expected = clip["waveform"].expand(-1, channels, -1)[..., :length]
    torch.testing.assert_close(out["waveform"], expected)
