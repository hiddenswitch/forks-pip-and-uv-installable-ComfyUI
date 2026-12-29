from fractions import Fraction
from unittest.mock import Mock

import pytest

from comfy_extras.nodes.nodes_music_cues import MusicVideoCue


def test_fractional_frames():
    video = Mock()
    video.get_frame_rate.return_value = Fraction(30000, 1001)
    video.get_duration.return_value = 10.01
    seconds, start, length, total = MusicVideoCue.execute(video, "frames", 90, 0, 48000, 1.0)
    assert seconds == pytest.approx(8.007)
    assert (start, length, total) == (144144, 336336, 480480)
    assert MusicVideoCue.execute(video, "seconds", 0, 3.003, 48000, 0)[2] == start
    with pytest.raises(ValueError):
        MusicVideoCue.execute(video, "frames", 1.2, 2, 48000, 0)
    with pytest.raises(ValueError):
        MusicVideoCue.execute(video, "seconds", 8, 12, 48000, 0)
