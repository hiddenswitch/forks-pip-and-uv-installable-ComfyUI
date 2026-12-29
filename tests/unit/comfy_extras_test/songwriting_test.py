import json
from unittest.mock import Mock

import pytest

from comfy_extras.nodes.nodes_songwriting import MusicStyleReference, SongwritingAssistant


def test_reference_chain():
    model = Mock()
    model.answer.side_effect = ["acoustic", "waltz", "lyrics"]
    first = MusicStyleReference.execute(model, {}, "instruments")[0]
    second, text = MusicStyleReference.execute(model, {}, "rhythm", first)
    assert len(first) == 1 and len(second) == 2
    assert text == "instruments: acoustic\nrhythm: waltz"
    result, refs = SongwritingAssistant.execute(model, "translate", "French", "singable", "words", 100, 0, 42, second)
    assert result == "lyrics" and json.loads(refs)[0] == ["instruments", "acoustic"]
    instruction = model.answer.call_args.args[0]
    assert all(x in instruction for x in ("French", "words", "waltz"))
    assert "Translate the above lyrics into French" in instruction.splitlines()[-1]
    with pytest.raises(ValueError):
        SongwritingAssistant.execute(model, "revise", "English", "brief", "", 100, 0, 42)
