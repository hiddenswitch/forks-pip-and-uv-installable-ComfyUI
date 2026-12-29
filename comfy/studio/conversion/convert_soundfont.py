"""Extract the exact sample bank used by the bundled MIDI playback example."""

import tarfile

from .convert_stem_fission import verify


def convert(source, destination):
    archive = source / "timgm6mb-soundfont_1.3.orig.tar.gz"
    verify(archive, "af8f3a00e416dfb262bcaa904a1c84df04a51b72bbc1313aed012bc754bdf99b")
    with tarfile.open(archive, "r:gz") as bank:
        with bank.extractfile("timgm6mb-soundfont_1.3/TimGM6mb.sf2") as stream:
            (destination / "TimGM6mb.sf2").write_bytes(stream.read())
