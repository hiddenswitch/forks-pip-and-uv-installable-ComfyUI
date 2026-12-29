"""Keep distributed Music Studio blueprints synchronized with their API prompts."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
STUDIO = ROOT / "docs" / "studio"


def test_catalog():
    catalog = json.loads((STUDIO / "manifest.json").read_text())
    assert len(catalog["workflows"]) >= 19
    assert sorted(w["prompt"] for w in catalog["workflows"]) == sorted(p.name for p in STUDIO.glob("[0-9]*.json"))
    for item in catalog["workflows"]:
        prompt = json.loads((STUDIO / item["prompt"]).read_text())
        assert item["nodes"] == sorted({n["class_type"] for n in prompt.values()})
        for model in item["models"]:
            assert len(catalog["checkpoints"][model]["sha256"]) == 64
            assert catalog["checkpoints"][model]["bytes"] > 0


@pytest.mark.parametrize("path", sorted(STUDIO.glob("[0-9]*.json")), ids=lambda p: p.stem)
def test_blueprint_links(path):
    prompt = json.loads(path.read_text())
    ui = json.loads((ROOT / "comfy" / "blueprints" / ("Studio " + path.name)).read_text())
    (graph,) = ui["definitions"]["subgraphs"]
    assert graph["id"] == ui["nodes"][0]["type"]
    nodes = {str(n["id"]): n for n in graph["nodes"]}
    links = {link["id"]: link for link in graph["links"]}
    assert nodes.keys() == prompt.keys()
    for idx, api in prompt.items():
        node = nodes[idx]
        assert api["class_type"] == node["type"]
        values = iter(node["widgets_values"])
        for slot, inp in enumerate(node["inputs"]):
            key = inp["name"]
            value = api["inputs"].get(key)
            if "widget" in inp:
                widget = next(values)
                if value is not None and not isinstance(value, list):
                    assert widget == value
                if key in ("seed", "noise_seed"):
                    assert next(values) == "fixed"
            if isinstance(value, list):
                src, port = value
                link = links.pop(inp["link"])
                assert (str(link["origin_id"]), link["origin_slot"]) == (src, port)
                assert (str(link["target_id"]), link["target_slot"]) == (idx, slot)
                assert link["id"] in nodes[src]["outputs"][port]["links"]
        assert not list(values)
    assert not links


def test_offline_preflight(tmp_path):
    import hashlib
    from tools.check_music_studio import check

    path = tmp_path / "fixture"
    catalog = {
        "workflows": [{"prompt": "01 test", "models": ["fixture"], "inputs": [], "runtime": []}],
        "checkpoints": {"fixture": {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}},
    }
    assert check(catalog, tmp_path, None, [1], True)
    path.write_bytes(b"xyz")
    assert check(catalog, tmp_path, None, [1], True)
    path.write_bytes(b"abc")
    assert not check(catalog, tmp_path, None, [], True)
