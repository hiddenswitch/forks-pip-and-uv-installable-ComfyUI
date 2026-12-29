import pytest
import torch
from comfy.audio_encoders import hearttranscriptor as ht
from comfy_extras.nodes import nodes_hearttranscriptor as nodes


def test_cached_lyrics_matches_causal_sequence():
    torch.manual_seed(19)
    model = ht.Decoder(width=16, heads=2, depth=2, vocab=32)
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.1)
    memory = torch.randn(1, 17, 16)
    full = model([3, 6, 8, 1], 0, memory, {})
    cache = {}
    model([3, 6, 8], 0, memory, cache)
    cached = model([1], 3, memory, cache)
    torch.testing.assert_close(cached, full)
    assert len(cache) == 4


def test_lyrics_timestamp_rules():
    config = {"suppress_tokens": [5], "begin_suppress_tokens": [ht.END], "max_initial_timestamp_index": 50}

    def pick(seq, *options):
        scores = torch.full((ht.STAMP + 1501,), -100.0)
        for i, option in enumerate(options):
            scores[option] = 20.0 - i
        return ht.next_token(scores, seq, config)

    assert pick([], 1, ht.STAMP + 51, ht.STAMP + 2) == ht.STAMP + 2
    assert pick([ht.STAMP], ht.STAMP + 4, 5, 2) == 2
    assert pick([ht.STAMP + 5, 2], ht.STAMP + 5, ht.STAMP + 6) == ht.STAMP + 6
    assert pick([ht.STAMP, 2, ht.STAMP + 8], 3, ht.STAMP + 8) == ht.STAMP + 8
    assert pick([ht.STAMP, 2, ht.STAMP + 8, ht.STAMP + 8], ht.STAMP + 9, 3) == 3


def test_lyrics_alignment_and_export():
    class Text:
        @staticmethod
        def decode(ids):
            return "".join({2: " Hello", 3: " world", 4: "!"}[i] for i in ids)

    tokens = [ht.STAMP, 2, 3, 4, ht.STAMP + 75]
    words = ht.aligned_words(tokens, [0, 5, 50, 60, 75], Text, 48000, 48000, 120000)
    assert words == [{"text": "Hello", "start": 52800, "end": 96000}, {"text": "world!", "start": 96000, "end": 120000}]
    lines = list(ht.segments(tokens, Text, 48000, 48000, 120000))
    assert ht.lrc_line(lines[0], 48000) == "[00:01.00]Hello world!"
    assert not lines[0]["window_end"] and lines[0]["end"] == 120000
    assert ht.alignment_frames(torch.eye(3).repeat_interleave(8, dim=1)[None]) == [0, 8, 16]
    assert ht.alignment_frames(torch.zeros(1, 1, 1)) == [0]
    assert nodes.TranscribeLyrics.define_schema().node_id == "TranscribeLyrics"
    with pytest.raises(ValueError):
        ht.HeartTranscriptor.transcribe(None, torch.empty(2, 2, 24), 48000, "auto")
