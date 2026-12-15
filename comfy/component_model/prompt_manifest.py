"""Atomic persistent prompt status and output manifests in ``<output_dir>/.prompts``."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from ..cmd import folder_paths

PENDING_PROMPT_TTL_SECONDS = 7200


def _manifest_path(prompt_id: str) -> Optional[Path]:
    if not isinstance(prompt_id, str) or not prompt_id:
        return None
    if prompt_id in (".", "..") or "/" in prompt_id or "\\" in prompt_id or "\x00" in prompt_id:
        return None
    output_dir = folder_paths.get_output_directory()
    if not output_dir:
        return None
    prompts_dir = (Path(output_dir).resolve() / ".prompts").resolve(strict=False)
    candidate = (prompts_dir / f"{prompt_id}.json").resolve(strict=False)
    if candidate.parent != prompts_dir or not candidate.is_relative_to(prompts_dir):
        return None
    return candidate


def read_prompt_manifest(prompt_id: str) -> Optional[dict[str, Any]]:
    path = _manifest_path(prompt_id)
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_prompt_manifest(
    prompt_id: str,
    status: str,
    *,
    owner: Optional[str] = None,
    outputs: Optional[dict[str, Any]] = None,
    error: Optional[dict[str, Any]] = None,
    created_at: Optional[float] = None,
) -> bool:
    path = _manifest_path(prompt_id)
    if path is None:
        return False
    existing = read_prompt_manifest(prompt_id)
    if existing is not None:
        if existing.get("status") == "cancelled" and status != "cancelled":
            return False
        if created_at is None and isinstance(existing.get("created_at"), (int, float)):
            created_at = existing["created_at"]
        if owner is None and isinstance(existing.get("owner"), str):
            owner = existing["owner"]

    now = time.time()
    payload: dict[str, Any] = {
        "prompt_id": prompt_id,
        "status": status,
        "created_at": created_at if created_at is not None else now,
        "updated_at": now,
    }
    if owner is not None:
        payload["owner"] = owner
    if outputs is not None:
        payload["outputs"] = outputs
    if error is not None:
        payload["error"] = error

    prompts_dir = path.parent
    try:
        os.makedirs(prompts_dir, mode=0o755, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{prompt_id}.", suffix=".tmp", dir=str(prompts_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, separators=(",", ":"))
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return True
    except OSError:
        return False
