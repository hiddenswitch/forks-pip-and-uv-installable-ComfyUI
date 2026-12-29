"""Check staged Music Studio assets without importing ComfyUI or opening network connections."""

import argparse
import ctypes
import ctypes.util
import hashlib
import json
from pathlib import Path
import sys


def check_library():
    name = ctypes.util.find_library("rubberband")
    if name:
        try:
            return hasattr(ctypes.CDLL(name), "rubberband_set_formant_scale")
        except OSError:
            return False
    return False


def check(catalog, root, inputs, selection, verify):
    entries = [entry for entry in catalog["workflows"] if not selection or int(entry["prompt"][:2]) in selection]
    unknown = set(selection) - {int(entry["prompt"][:2]) for entry in entries}
    if unknown:
        raise ValueError(f"Unknown Studio numbers {sorted(unknown)}")
    issues = []
    for key in sorted({key for entry in entries for key in entry["models"]}):
        path = root / key
        expected = catalog["checkpoints"][key]
        if not path.is_file():
            issues.append(f"Missing {path}")
        elif path.stat().st_size != expected["bytes"]:
            issues.append(f"Different byte count for {path}")
        elif verify:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != expected["sha256"]:
                issues.append(f"Different SHA-256 for {path}")
    if inputs is not None:
        for name in sorted({item for entry in entries for item in entry["inputs"]}):
            if not (inputs / name).is_file():
                issues.append(f"Missing input {inputs / name}")
    if any("Rubber Band >=3" in entry["runtime"] for entry in entries) and not check_library():
        issues.append("Rubber Band shared library version 3 or newer required")
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*", help="Workflow numbers. Omit for all.")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--inputs", type=Path, help="Check the example input filenames as well")
    parser.add_argument("--size-only", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "docs/studio/manifest.json"
    problems = check(json.loads(manifest.read_text()), args.models, args.inputs, args.numbers, not args.size_only)
    if problems:
        sys.exit("\n".join(problems))
    sys.stdout.write("Selected Music Studio assets verified.\n")
