from __future__ import annotations

import re
from typing import Sequence

SENSITIVE_EXTRA_DATA_KEYS = ("auth_token_comfy_org", "api_key_comfy_org")

_URI_CREDENTIALS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+@)")
_SENSITIVE_FLAG_RE = re.compile(
    r"^--.*(?:connection-uri|database-url|api-key|apikey|token|secret|password|credentials)(?:=|$)",
    re.IGNORECASE,
)


def redact_uri(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    return _URI_CREDENTIALS_RE.sub(r"\1[REDACTED]@", text)


def redact_argv(argv: Sequence[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for arg in argv:
        if redact_next:
            redacted.append("[REDACTED]")
            redact_next = False
            continue
        if _SENSITIVE_FLAG_RE.match(arg):
            if "=" in arg:
                flag, _ = arg.split("=", 1)
                redacted.append(f"{flag}=[REDACTED]")
            else:
                redacted.append(arg)
                redact_next = True
            continue
        redacted.append(redact_uri(arg))
    return redacted
