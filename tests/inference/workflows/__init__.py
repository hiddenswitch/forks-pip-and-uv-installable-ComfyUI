"""API prompts exercised by inference and CLI tests."""
from importlib.resources import files


def all_workflow_files():
    roots = (files(__name__), files("comfy.ldm.magi2") / "workflows")
    return {f.name: f for root in roots for f in root.iterdir() if f.is_file() and f.name.endswith(".json")}
