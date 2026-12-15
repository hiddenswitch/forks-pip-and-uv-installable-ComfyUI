from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from asyncio import AbstractEventLoop
from collections import Counter
from functools import partial
from typing import Any, Dict, NewType, Optional, TypeVar

import PIL.Image
from aio_pika import DeliveryMode
from aio_pika.patterns import RPC

from ..component_model.executor_types import (
    ExecInfo,
    ExecutorToClientProgress,
    QueueInfo,
    SendSyncData,
    SendSyncEvent,
    StatusMessage,
    UnencodedPreviewImageMessage,
)
from ..component_model.queue_types import BinaryEventTypes

logger = logging.getLogger(__name__)

T = TypeVar("T")
Base64Json = NewType("Base64Json", str)
# Kept as an alias only for static typing compatibility; pickle is never used.
Base64Pickled = Base64Json


def _to_json_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)) and not isinstance(obj, BinaryEventTypes):
        return obj
    if isinstance(obj, BinaryEventTypes):
        return {"__comfy_type__": "binary_event", "value": int(obj.value)}
    if isinstance(obj, (bytes, bytearray)):
        return {"__comfy_type__": "bytes", "b64": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, UnencodedPreviewImageMessage):
        fmt = "PNG" if str(obj.format).upper() == "PNG" else "JPEG"
        buf = io.BytesIO()
        obj.pil_image.save(buf, format=fmt)
        return {
            "__comfy_type__": "preview_image",
            "format": fmt,
            "b64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "max_size": int(obj.max_size),
            "node_id": str(obj.node_id),
            "task_id": str(obj.task_id),
        }
    if (
        isinstance(obj, tuple)
        and len(obj) == 2
        and isinstance(obj[0], UnencodedPreviewImageMessage)
        and isinstance(obj[1], dict)
    ):
        return {
            "__comfy_type__": "preview_with_metadata",
            "preview": _to_json_value(obj[0]),
            "metadata": _to_json_value(obj[1]),
        }
    if isinstance(obj, dict):
        return {str(k): _to_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_value(v) for v in obj]
    raise TypeError(f"Unsupported distributed progress value type: {type(obj).__name__}")


def _from_json_value(val: Any) -> Any:
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, list):
        return [_from_json_value(v) for v in val]
    if isinstance(val, dict):
        tag = val.get("__comfy_type__")
        if tag is None:
            return {k: _from_json_value(v) for k, v in val.items()}
        if tag == "binary_event":
            return BinaryEventTypes(int(val["value"]))
        if tag == "bytes":
            return base64.b64decode(val["b64"], validate=True)
        if tag == "preview_image":
            fmt = val["format"]
            if fmt not in ("PNG", "JPEG"):
                raise ValueError(f"Invalid preview image format: {fmt!r}")
            raw = base64.b64decode(val["b64"], validate=True)
            img = PIL.Image.open(io.BytesIO(raw))
            img.load()
            return UnencodedPreviewImageMessage(
                fmt,
                img,
                int(val.get("max_size", 512)),
                str(val.get("node_id", "")),
                str(val.get("task_id", "")),
            )
        if tag == "preview_with_metadata":
            preview = _from_json_value(val["preview"])
            metadata = _from_json_value(val["metadata"])
            if not isinstance(preview, UnencodedPreviewImageMessage) or not isinstance(metadata, dict):
                raise ValueError("Invalid preview_with_metadata payload")
            return (preview, metadata)
        raise ValueError(f"Unsupported __comfy_type__: {tag!r}")
    raise ValueError(f"Invalid JSON value type: {type(val).__name__}")


def obj2base64(obj: T) -> Base64Json:
    encoded = json.dumps(_to_json_value(obj), separators=(",", ":")).encode("utf-8")
    return Base64Json(base64.b64encode(encoded).decode("ascii"))


def base642obj(data: Any) -> Any:
    if isinstance(data, str):
        try:
            raw = base64.b64decode(data, validate=True)
            if raw.startswith(b"\x80"):
                raise ValueError("Pickle payloads are forbidden on distributed progress queues")
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Invalid distributed progress JSON payload") from exc
        return _from_json_value(parsed)
    return _from_json_value(data)


async def _progress(
    event: Any,
    data: Any,
    user_id: Optional[str] = None,
    caller_server: Optional[ExecutorToClientProgress] = None,
) -> None:
    assert caller_server is not None
    assert user_id is not None
    try:
        decoded_event = base642obj(event) if isinstance(event, str) else _from_json_value(event)
        decoded_data = base642obj(data) if isinstance(data, str) else _from_json_value(data)
    except ValueError:
        logger.warning("Dropped malformed or non-JSON distributed progress event for user_id=%s", user_id)
        return

    caller_server.send_sync(decoded_event, decoded_data, sid=user_id)


def _get_name(queue_name: str, user_id: str) -> str:
    return f"{queue_name}.{user_id}.progress"


class DistributedExecutorToClientProgress(ExecutorToClientProgress):
    def __init__(self, rpc: RPC, queue_name: str, loop: AbstractEventLoop):
        self._rpc = rpc
        self._queue_name = queue_name
        self._loop = loop

        self.client_id = None
        self.node_id = None
        self.last_node_id = None
        self.last_prompt_id = None

    @property
    def receive_all_progress_notifications(self) -> bool:
        return True

    async def send(self, event: SendSyncEvent, data: SendSyncData, user_id: Optional[str]) -> None:
        assert user_id is not None, f"event={event} data={data}"
        try:
            payload = {"event": obj2base64(event), "data": obj2base64(data)}
            _ = asyncio.create_task(
                self._rpc.call(
                    _get_name(self._queue_name, user_id),
                    payload,
                    expiration=1000,
                    delivery_mode=DeliveryMode.NOT_PERSISTENT,
                )
            )
        except asyncio.TimeoutError:
            pass

    def send_sync(
        self,
        event: SendSyncEvent,
        data: SendSyncData,
        sid: Optional[str] = None,
    ):
        asyncio.run_coroutine_threadsafe(self.send(event, data, sid), self._loop)

    def queue_updated(self, queue_remaining: Optional[int] = None):
        self.send_sync("status", StatusMessage(status=QueueInfo(exec_info=ExecInfo(queue_remaining=queue_remaining))))


class ProgressHandlers:
    def __init__(self, rpc: RPC, caller_server: Optional[ExecutorToClientProgress], queue_name: str):
        self._rpc = rpc
        self._caller_server = caller_server
        self._progress_handlers: Dict[str, Any] = {}
        self._users: Counter[str] = Counter()
        self._lock = asyncio.Lock()
        self._queue_name = queue_name

    async def register_progress(self, user_id: str):
        """Receives progress for this user until every registration is matched by unregister_progress."""
        async with self._lock:
            if user_id not in self._progress_handlers:
                handler = partial(_progress, user_id=user_id, caller_server=self._caller_server)
                await self._rpc.register(_get_name(self._queue_name, user_id), handler)
                self._progress_handlers[user_id] = handler
            self._users[user_id] += 1

    async def unregister_progress(self, user_id: str):
        async with self._lock:
            self._users[user_id] -= 1
            if self._users[user_id] > 0 or user_id not in self._progress_handlers:
                return
            del self._users[user_id]
            await self._unregister(self._progress_handlers.pop(user_id))

    async def _unregister(self, handler):
        queue = self._rpc.queues.get(handler)
        await self._rpc.unregister(handler)
        if queue is not None and (await queue.declare()).consumer_count == 0:
            await queue.delete(if_unused=False, if_empty=False)

    async def unregister_all(self):
        async with self._lock:
            for handler in self._progress_handlers.values():
                await self._unregister(handler)
            self._progress_handlers.clear()
            self._users.clear()
