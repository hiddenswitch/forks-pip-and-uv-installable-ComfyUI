from __future__ import annotations

import asyncio
from typing import AsyncIterator, Optional

PROMPT_EVENT_TYPES = ("execution_start", "execution_cached", "executing", "progress_state")


class PromptEvents:
    """
    The latest event of each type for one prompt. A reader that joins late or reads slowly gets the current state, not
    every step that led to it.
    """

    def __init__(self, owner: Optional[str]):
        self.owner = owner
        self._latest: dict[str, tuple[int, dict]] = {}
        self._version = 0
        self._changed = asyncio.Event()

    def publish(self, event: str, data: dict):
        self._version += 1
        self._latest[event] = (self._version, data)
        self._changed.set()
        self._changed = asyncio.Event()

    async def read(self, idle_seconds: float = 15.0) -> AsyncIterator[Optional[tuple[str, dict]]]:
        """Yields events until "finished", and None whenever nothing happened for idle_seconds."""
        seen = 0
        while True:
            changed = self._changed
            pending = sorted((version, event) for event, (version, _) in self._latest.items() if version > seen)
            for seen, event in pending:
                yield event, self._latest[event][1]
                if event == "finished":
                    return
            if not pending:
                try:
                    await asyncio.wait_for(changed.wait(), idle_seconds)
                except asyncio.TimeoutError:
                    yield None
