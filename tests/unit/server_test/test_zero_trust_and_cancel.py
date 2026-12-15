"""Zero-trust hardening, targeted prompt cancellation, and persistent output manifest tests."""

import asyncio
import base64
import io
import json
import logging
import pickle
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import jwt
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric import rsa
from PIL import Image

from comfy.cli_args import default_configuration
from comfy.cmd import execution, folder_paths
from comfy.cmd.execution import PromptQueue
from comfy.cmd.server import PromptServer
from comfy.component_model.executor_types import (
    ExecInfo,
    QueueInfo,
    StatusMessage,
    UnencodedPreviewImageMessage,
)
from comfy.component_model.file_output_path import file_output_path
from comfy.component_model.queue_types import (
    BinaryEventTypes,
    ExecutionStatus,
    QueueItem,
    QueueTuple,
    TaskInvocation,
)
from comfy.distributed import distributed_progress
from comfy.distributed.distributed_progress import DistributedExecutorToClientProgress, _progress
from comfy.distributed.distributed_prompt_queue import DistributedPromptQueue
from comfy.distributed.distributed_prompt_worker import DistributedPromptWorker
from comfy.distributed.history import History
from comfy.execution_context import context_configuration
from comfy_extras.nodes.nodes_open_api import LoadImageFromURL

ISSUER = "https://login.example/realms/test"
AUDIENCE = "comfyui"
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PROMPT = {"1": {"class_type": "Test", "inputs": {}}}
ASYNC = {"Prefer": "respond-async"}


def signed(sub, key=KEY, **claims):
    payload = {"sub": sub, "iss": ISSUER, "aud": AUDIENCE, "exp": time.time() + 120, **claims}
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": "k1"})


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


@pytest_asyncio.fixture
async def jwks_url():
    key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))

    async def keys(_):
        return web.json_response({"keys": [{**key, "kid": "k1", "use": "sig", "alg": "RS256"}]})

    app = web.Application()
    app.router.add_get("/keys", keys)
    async with TestServer(app) as server:
        yield str(server.make_url("/keys"))


class ControllableAsyncQueue:
    """Async prompt queue where individual prompts can be released or interrupted independently."""

    def __init__(self):
        self.history = History()
        self.in_progress: dict[str, QueueItem] = {}
        self.pending: list[QueueItem] = []
        self.releases: dict[str, asyncio.Event] = {}
        self.interrupted: list[str] = []
        self.deleted: list[str] = []
        self.hold_in_pending = False

    def size(self):
        return len(self.pending) + len(self.in_progress)

    def get_tasks_remaining(self):
        return self.size()

    def get_current_queue(self):
        return (
            [item.queue_tuple for item in self.in_progress.values()],
            [item.queue_tuple for item in self.pending],
        )

    def get_current_queue_volatile(self):
        return self.get_current_queue()

    def get_job_list_snapshot(self, include_history):
        running, queued = self.get_current_queue()
        return running, queued, (self.history.copy() if include_history else {})

    def get_job_outputs_snapshot(self, prompt_id):
        if prompt_id in self.in_progress or any(i.prompt_id == prompt_id for i in self.pending):
            return {}, None
        entry = self.history.copy(prompt_id=prompt_id).get(prompt_id)
        if entry is not None:
            return entry["outputs"], entry.get("output_revision")
        return None

    def get_history(self, prompt_id=None, max_items=None, offset=None, map_function=None):
        data = self.history.copy(prompt_id=prompt_id, max_items=max_items, offset=offset)
        if map_function is not None:
            return {k: map_function(v) for k, v in data.items()}
        return data

    def delete_history_item(self, id_to_delete):
        self.history.pop(id_to_delete)

    def wipe_history(self):
        self.history.clear()

    def wipe_queue(self):
        self.pending.clear()

    def delete_queue_item(self, fn):
        for idx, item in enumerate(self.pending):
            if fn(item.queue_tuple):
                removed = self.pending.pop(idx)
                self.deleted.append(removed.prompt_id)
                if removed.completed and not removed.completed.done():
                    removed.completed.set_exception(RuntimeError("cancelled"))
                return True
        return False

    def interrupt_if_running(self, prompt_id):
        if prompt_id in self.in_progress:
            self.interrupted.append(prompt_id)
            ev = self.releases.get(prompt_id)
            if ev:
                ev.set()
            return True
        return False

    def interrupt_prompt(self, prompt_id):
        if prompt_id is None:
            for pid in list(self.in_progress):
                self.interrupt_if_running(pid)
        else:
            self.interrupt_if_running(prompt_id)

    async def put_async(self, item: QueueItem):
        ev = asyncio.Event()
        self.releases[item.prompt_id] = ev
        if self.hold_in_pending:
            self.pending.append(item)
            await ev.wait()
            if item.prompt_id in self.deleted:
                raise RuntimeError("cancelled while pending")
        else:
            self.in_progress[item.prompt_id] = item
            try:
                await ev.wait()
            finally:
                self.in_progress.pop(item.prompt_id, None)
        if item.prompt_id in self.interrupted:
            status = ExecutionStatus("error", False, [("execution_interrupted", {"prompt_id": item.prompt_id})])
            self.history.put(item, {}, status)
            return TaskInvocation(item.prompt_id, {}, status)
        outputs = {"save": {"images": [{"filename": f"{item.prompt_id}.png", "subfolder": "", "type": "output"}]}}
        status = ExecutionStatus("success", True, [])
        self.history.put(item, outputs, status)
        return TaskInvocation(item.prompt_id, outputs, status)


def build_server(monkeypatch, tmp_path, queue=None, **cfg_overrides):
    output_dir = tmp_path / "output"
    input_dir = tmp_path / "input"
    output_dir.mkdir(exist_ok=True)
    input_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(output_dir))
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(input_dir))
    monkeypatch.setattr(
        folder_paths,
        "get_directory_by_type",
        lambda t: str(output_dir if t == "output" else input_dir),
    )

    async def valid(*_):
        return True, None, ["1"], {}

    monkeypatch.setattr(execution, "validate_prompt", valid)
    cfg = default_configuration()
    cfg.update(cfg_overrides)
    with context_configuration(cfg):
        server = PromptServer(asyncio.get_running_loop())
    server.prompt_queue = queue or ControllableAsyncQueue()
    server.app.add_routes(server.routes)
    return server


# ---------------------------------------------------------------------------
# 1. Targeted Prompt Cancellation & Owner Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_targeted_cancel_and_owner_isolation(monkeypatch, tmp_path, jwks_url):
    queue = ControllableAsyncQueue()
    server = build_server(monkeypatch, tmp_path, queue=queue, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)
    alice, bob = bearer(signed("alice")), bearer(signed("bob"))

    async with TestClient(TestServer(server.app)) as client:
        r_a = await client.post("/api/v1/prompts", json=PROMPT, headers={**ASYNC, **alice})
        r_b = await client.post("/api/v1/prompts", json=PROMPT, headers={**ASYNC, **bob})
        assert r_a.status == 202 and r_b.status == 202
        pid_a = (await r_a.json())["prompt_id"]
        pid_b = (await r_b.json())["prompt_id"]
        await asyncio.sleep(0.02)

        # Bob cannot cancel Alice's running prompt via DELETE or POST /cancel
        assert (await client.delete(f"/api/v1/prompts/{pid_a}", headers=bob)).status == 404
        assert (await client.post(f"/api/v1/prompts/{pid_a}/cancel", headers=bob)).status == 404
        assert queue.interrupted == []

        # Alice cancels ONLY her own prompt; Bob's prompt keeps running untouched!
        cancel_res = await client.delete(f"/api/v1/prompts/{pid_a}", headers=alice)
        assert cancel_res.status == 200
        body = await cancel_res.json()
        assert body["cancelled"] is True
        assert queue.interrupted == [pid_a]
        assert pid_b in queue.in_progress

        # Bob's prompt completes normally
        queue.releases[pid_b].set()
        await asyncio.gather(*list(server.background_tasks.values()), return_exceptions=True)
        res_b = await client.get(f"/api/v1/prompts/{pid_b}", headers=bob)
        assert res_b.status == 200
        assert (await res_b.json())["save"]["images"][0]["filename"] == f"{pid_b}.png"


@pytest.mark.asyncio
async def test_targeted_cancel_dequeues_pending_prompt(monkeypatch, tmp_path, jwks_url):
    queue = ControllableAsyncQueue()
    queue.hold_in_pending = True
    server = build_server(monkeypatch, tmp_path, queue=queue, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)
    alice = bearer(signed("alice"))

    async with TestClient(TestServer(server.app)) as client:
        r = await client.post("/api/v1/prompts", json=PROMPT, headers={**ASYNC, **alice})
        pid = (await r.json())["prompt_id"]
        await asyncio.sleep(0.02)
        assert any(i.prompt_id == pid for i in queue.pending)

        res = await client.post(f"/api/v1/prompts/{pid}/cancel", headers=alice)
        assert res.status == 200
        assert (await res.json())["cancelled"] is True
        assert queue.deleted == [pid]
        assert queue.interrupted == []


# ---------------------------------------------------------------------------
# 2. Persistent Prompt Output Manifest Across Frontend Restart
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_persistent_prompt_manifest_survives_frontend_restart(monkeypatch, tmp_path, jwks_url):
    alice, bob = bearer(signed("alice")), bearer(signed("bob"))
    queue1 = ControllableAsyncQueue()
    server1 = build_server(monkeypatch, tmp_path, queue=queue1, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)

    async with TestClient(TestServer(server1.app)) as client1:
        r = await client1.post("/api/v1/prompts", json=PROMPT, headers={**ASYNC, **alice})
        assert r.status == 202
        pid = (await r.json())["prompt_id"]
        await asyncio.sleep(0.02)

    manifest_file = tmp_path / "output" / ".prompts" / f"{pid}.json"
    assert manifest_file.is_file()
    pending_manifest = json.loads(manifest_file.read_text())
    assert pending_manifest["status"] == "pending"
    assert pending_manifest["owner"] == "alice"

    # Simulate pod restart: completely fresh PromptServer with empty in-memory queue & history!
    queue2 = ControllableAsyncQueue()
    server2 = build_server(monkeypatch, tmp_path, queue=queue2, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)
    async with TestClient(TestServer(server2.app)) as client2:
        # While still pending within TTL -> 204 for owner, 404 for Bob!
        assert (await client2.get(f"/api/v1/prompts/{pid}", headers=bob)).status == 404
        assert (await client2.get(f"/api/v1/prompts/{pid}", headers=alice)).status == 204

    # Now worker finishes (or original background task completes) and writes outputs to manifest
    queue1.releases[pid].set()
    await asyncio.gather(*list(server1.background_tasks.values()), return_exceptions=True)
    completed_manifest = json.loads(manifest_file.read_text())
    assert completed_manifest["status"] == "completed"

    # Fresh restarted server recovers completed 200 outputs for Alice, still 404 for Bob!
    queue3 = ControllableAsyncQueue()
    server3 = build_server(monkeypatch, tmp_path, queue=queue3, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)
    async with TestClient(TestServer(server3.app)) as client3:
        assert (await client3.get(f"/api/v1/prompts/{pid}", headers=bob)).status == 404
        done = await client3.get(f"/api/v1/prompts/{pid}", headers=alice)
        assert done.status == 200
        assert (await done.json())["save"]["images"][0]["filename"] == f"{pid}.png"


# ---------------------------------------------------------------------------
# 3. Fix #1 (/view path traversal) & Fix #3 (Multipart filename traversal)
# ---------------------------------------------------------------------------


def test_file_output_path_rejects_traversal_backslash_null_and_symlinks(monkeypatch, tmp_path):
    root = tmp_path / "output"
    root.mkdir()
    (root / "ok.png").write_bytes(b"ok")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "escape_link.png").symlink_to(outside)

    monkeypatch.setattr(folder_paths, "get_directory_by_type", lambda _: str(root))
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(root))

    assert file_output_path("ok.png") == str((root / "ok.png").resolve())

    for bad_name, bad_sub in [
        ("../outside.txt", None),
        ("..\\outside.txt", None),
        ("outside.txt", ".."),
        ("outside.txt", "..\\"),
        ("ok.png\x00.txt", None),
        ("escape_link.png", None),
        (str(outside), None),
    ]:
        with pytest.raises((PermissionError, ValueError)):
            file_output_path(bad_name, subfolder=bad_sub)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_filename",
    [
        "../escaped.py",
        "..\\escaped.py",
        "subdir/nested.png",
        ".",
        "..",
        ".hidden.png",
        "null\x00byte.png",
    ],
)
async def test_multipart_prompt_rejects_unsafe_filenames(monkeypatch, tmp_path, bad_filename):
    server = build_server(monkeypatch, tmp_path)
    boundary = "comfyboundary12345"
    raw_body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{bad_filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
        f"malicious\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    async with TestClient(TestServer(server.app)) as client:
        ct = f"multipart/form-data+respond-async; boundary={boundary}"
        resp = await client.post("/api/v1/prompts", data=raw_body, headers={"Content-Type": ct})
        assert resp.status == 400
    assert list((tmp_path / "input").iterdir()) == []
    assert not (tmp_path / "escaped.py").exists()


# ---------------------------------------------------------------------------
# 4. Fix #4: No Pickle RCE in distributed_progress.py
# ---------------------------------------------------------------------------


class _ExploitPayload:
    triggered = False

    def __reduce__(self):
        return (_trigger_exploit, ())


def _trigger_exploit():
    _ExploitPayload.triggered = True
    return "pwned"


@pytest.mark.asyncio
async def test_distributed_progress_uses_json_and_blocks_pickle_rce():
    assert "pickle" not in distributed_progress.__dict__

    _ExploitPayload.triggered = False
    malicious_b64 = base64.b64encode(pickle.dumps(_ExploitPayload())).decode()

    received = []
    fake_server = SimpleNamespace(send_sync=lambda ev, data, sid=None: received.append((ev, data, sid)))

    # Attempting to decode or deliver a pickled payload must NOT execute __reduce__
    with pytest.raises(ValueError):
        distributed_progress.base642obj(malicious_b64)
    await _progress(malicious_b64, malicious_b64, user_id="alice", caller_server=fake_server)
    assert _ExploitPayload.triggered is False
    assert received == []

    # Legitimate JSON progress messages (dict, StatusMessage, BinaryEventTypes, preview image) round-trip cleanly
    calls = []
    fake_rpc = SimpleNamespace(call=AsyncMock(side_effect=lambda q, kwargs, **opts: calls.append((q, kwargs))))
    loop = asyncio.get_running_loop()
    sender = DistributedExecutorToClientProgress(fake_rpc, "spellsource-art", loop)

    await sender.send("progress_state", {"prompt_id": "p1", "nodes": {"1": {"value": 2, "max": 8}}}, "alice")
    await sender.send("status", StatusMessage(status=QueueInfo(exec_info=ExecInfo(queue_remaining=1))), "alice")
    await sender.send(BinaryEventTypes.TEXT, b"hello", "alice")
    img = Image.new("RGB", (4, 3), (12, 34, 56))
    await sender.send(
        BinaryEventTypes.UNENCODED_PREVIEW_IMAGE,
        UnencodedPreviewImageMessage("PNG", img, 128, "node1", "p1"),
        "alice",
    )
    await asyncio.sleep(0.05)
    assert len(calls) == 4

    for _, payload in calls:
        # Ensure wire payload contains pure JSON-safe values (no pickle headers)
        json.dumps(payload)
        await _progress(payload["event"], payload["data"], user_id="alice", caller_server=fake_server)

    assert len(received) == 4
    assert received[0] == ("progress_state", {"prompt_id": "p1", "nodes": {"1": {"value": 2, "max": 8}}}, "alice")
    assert received[1][0] == "status" and received[1][1]["status"]["exec_info"]["queue_remaining"] == 1
    assert received[2] == (BinaryEventTypes.TEXT, b"hello", "alice")
    assert received[3][0] == BinaryEventTypes.UNENCODED_PREVIEW_IMAGE
    preview = received[3][1]
    assert isinstance(preview, UnencodedPreviewImageMessage)
    assert preview.pil_image.size == (4, 3)


# ---------------------------------------------------------------------------
# 5. Fix #5: AMQP / Credential Redaction in /system_stats & Worker Logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system_stats_and_worker_logs_redact_credentials(monkeypatch, tmp_path, caplog):
    secret_amqp = "amqp://default_user_abc:SuperSecretPass123@art-amqp.spellsource.svc:5672/"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "comfyui",
            "serve",
            "--listen",
            "0.0.0.0",
            "--distributed-queue-connection-uri",
            secret_amqp,
            f"--distributed-queue-connection-uri={secret_amqp}",
            "--openai-api-key",
            "sk-live-secret-999",
            "https://admin:TopSecret99@internal.example/hook",
        ],
    )
    server = build_server(monkeypatch, tmp_path)
    async with TestClient(TestServer(server.app)) as client:
        resp = await client.get("/system_stats")
        assert resp.status == 200
        raw = await resp.text()
        assert "SuperSecretPass123" not in raw
        assert "default_user_abc" not in raw
        assert "sk-live-secret-999" not in raw
        assert "TopSecret99" not in raw

    from aiormq import AMQPConnectionError
    from comfy.distributed import distributed_prompt_worker as worker_mod

    async def fail_connect(*_a, **_kw):
        raise AMQPConnectionError("broker unreachable")

    monkeypatch.setattr(worker_mod, "connect_robust", fail_connect)
    worker = DistributedPromptWorker(connection_uri=secret_amqp, health_check_port=0)
    monkeypatch.setattr(worker, "_start_health_check_server", AsyncMock())
    caplog.set_level(logging.ERROR)
    with pytest.raises(AMQPConnectionError):
        await worker.init()
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "SuperSecretPass123" not in logged
    assert "default_user_abc" not in logged


# ---------------------------------------------------------------------------
# 6. Fix #11: Block local://, file://, non-HTTP(S)/data schemes & SSRF
# ---------------------------------------------------------------------------


def test_folder_paths_rejects_uri_schemes(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"123")

    for uri in [
        f"local://{secret}",
        f"file://{secret}",
        "pkg://comfy/default_workflow.json",
        "http://example.com/a.png",
        "s3://bucket/a.png",
    ]:
        with pytest.raises(ValueError):
            folder_paths.get_annotated_filepath(uri)
        assert folder_paths.exists_annotated_filepath(uri) is False


def test_load_image_from_url_allows_data_uri_and_blocks_local_and_ssrf(tmp_path):
    local_img = tmp_path / "local.png"
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 200, 30)).save(buf, format="PNG")
    local_img.write_bytes(buf.getvalue())
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    node = LoadImageFromURL()
    img, mask = node.execute(value=data_uri)
    assert tuple(img.shape) == (1, 2, 2, 3)

    for forbidden in [
        f"local://{local_img}",
        f"file://{local_img}",
        str(local_img),
        "../secret.png",
        "s3://bucket/key.png",
        f"simplecache::file://{local_img}",
        "http://127.0.0.1:8188/view?filename=x.png",
        "http://localhost:8188/a.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.42.0.5:8080/internal.png",
        "http://192.168.1.1/a.png",
        "http://[::1]:8188/a.png",
    ]:
        with pytest.raises(ValueError):
            node.execute(value=forbidden)


# ---------------------------------------------------------------------------
# 7. Fix #6-#10: Owner Scoping on /history, /queue, /ws, broadcasts, --enforce-auth
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enforce_auth_and_owner_scoping_across_routes_and_ws(monkeypatch, tmp_path):
    server = build_server(monkeypatch, tmp_path, enforce_auth=True)
    queue = PromptQueue(server)
    server.prompt_queue = queue

    alice = {"X-Comfy-Owner": "alice"}
    bob = {"X-Comfy-Owner": "bob"}

    async with TestClient(TestServer(server.app)) as client:
        # /health is open; other routes require identity when enforce_auth=True
        assert (await client.get("/health")).status == 200
        assert (await client.get("/queue")).status == 401
        assert (await client.get("/history")).status == 401

        # Put one pending job for Alice and one for Bob, plus one history item each
        item_a = QueueItem(QueueTuple(1.0, "aaaaaaaa-aaaa-4aaa-aaaa-aaaaaaaaaaaa", {"a": {"class_type": " secret_a", "inputs": {}}}, {"client_id": "alice", "owner": "alice"}, ["a"], None), None)
        item_b = QueueItem(QueueTuple(2.0, "bbbbbbbb-bbbb-4bbb-bbbb-bbbbbbbbbbbb", {"b": {"class_type": "secret_b", "inputs": {}}}, {"client_id": "bob", "owner": "bob"}, ["b"], None), None)
        queue.put(item_a)
        queue.put(item_b)

        hist_a_id = "11111111-1111-4111-8111-111111111111"
        hist_b_id = "22222222-2222-4222-8222-222222222222"
        queue.currently_running[hist_a_id] = QueueItem(QueueTuple(3.0, hist_a_id, {"ha": {"class_type": "AliceNode", "inputs": {}}}, {"client_id": "alice", "owner": "alice"}, ["ha"], None), None)
        queue.task_done(hist_a_id, {"outputs": {"ha": {"images": []}}, "meta": {}}, ExecutionStatus("success", True, []))
        queue.currently_running[hist_b_id] = QueueItem(QueueTuple(4.0, hist_b_id, {"hb": {"class_type": "BobNode", "inputs": {}}}, {"client_id": "bob", "owner": "bob"}, ["hb"], None), None)
        queue.task_done(hist_b_id, {"outputs": {"hb": {"images": []}}, "meta": {}}, ExecutionStatus("success", True, []))

        # /queue & /prompt show ONLY caller's jobs
        q_alice = await (await client.get("/queue", headers=alice)).json()
        assert [row[1] for row in q_alice["queue_pending"]] == [item_a.prompt_id]
        p_alice = await (await client.get("/prompt", headers=alice)).json()
        assert p_alice["exec_info"]["queue_remaining"] == 1

        # /history & /history/{id} & GET /api/v1/prompts show ONLY caller's history
        h_bob = await (await client.get("/history", headers=bob)).json()
        assert set(h_bob.keys()) == {hist_b_id}
        assert await (await client.get(f"/history/{hist_a_id}", headers=bob)).json() == {}
        last_bob = await (await client.get("/api/v1/prompts", headers=bob)).json()
        assert "hb" in last_bob and "ha" not in last_bob

        # Bob clearing queue & history ONLY clears Bob's entries; Alice's remain intact!
        assert (await client.post("/queue", json={"clear": True}, headers=bob)).status == 200
        assert (await client.post("/history", json={"clear": True}, headers=bob)).status == 200
        q_alice_after = await (await client.get("/queue", headers=alice)).json()
        assert [row[1] for row in q_alice_after["queue_pending"]] == [item_a.prompt_id]
        h_alice_after = await (await client.get("/history", headers=alice)).json()
        assert set(h_alice_after.keys()) == {hist_a_id}

        # WebSocket takeover prevention & private prompt broadcast isolation
        async with client.ws_connect("/ws?clientId=alice", headers=alice) as ws_alice:
            assert (await ws_alice.receive_json())["data"]["sid"] == "alice"
            async with client.ws_connect("/ws?clientId=alice", headers=bob) as ws_bob:
                assert (await ws_bob.receive_json())["data"]["sid"] == "bob"
                # Server sends prompt completion with sid=None -> must NOT broadcast to Bob!
                await server.send("executing", {"node": None, "prompt_id": hist_a_id}, sid=None)
                await server.send("executing", {"node": None, "prompt_id": hist_a_id}, sid="alice")
                msg_alice = await asyncio.wait_for(ws_alice.receive_json(), timeout=2)
                assert msg_alice["data"]["prompt_id"] == hist_a_id
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(ws_bob.receive_json(), timeout=0.15)


@pytest.mark.asyncio
async def test_distributed_worker_writes_manifest_and_handles_targeted_cancel(monkeypatch, tmp_path):
    from comfy.component_model.prompt_manifest import read_prompt_manifest, write_prompt_manifest

    output_dir = tmp_path / "output"
    output_dir.mkdir()
    monkeypatch.setattr(folder_paths, "get_output_directory", lambda: str(output_dir))

    registered: dict[str, object] = {}

    class FakeRpc:
        queues: dict = {}

        async def register(self, name, fn):
            registered[name] = fn

        async def unregister(self, fn):
            for k, v in list(registered.items()):
                if v is fn:
                    registered.pop(k, None)

    started = asyncio.Event()
    release = asyncio.Event()
    interrupt_called = []
    from comfy import interruption

    monkeypatch.setattr(interruption, "interrupt_current_processing", lambda *a: interrupt_called.append(True))

    class FakeEmbeddedComfy:
        is_running = True
        history = SimpleNamespace(get_status=lambda _pid: ExecutionStatus("success", True, []))

        async def queue_prompt(self, prompt, prompt_id, client_id=None):
            started.set()
            await release.wait()
            return {"save": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}

    worker = DistributedPromptWorker(embedded_comfy_client=FakeEmbeddedComfy(), queue_name="spellsource-art")
    worker._rpc = FakeRpc()
    token = jwt.encode({"sub": "alice"}, key="", algorithm="none")

    # 1. Pre-cancelled manifest skips GPU execution immediately
    pre_id = "99999999-9999-4999-8999-999999999999"
    write_prompt_manifest(pre_id, "cancelled", owner="alice")
    pre_reply = await worker._do_work_item({"prompt_id": pre_id, "prompt": PROMPT, "user_token": token})
    assert pre_reply["execution_status"].status_str == "error"
    assert not started.is_set()

    # 2. Running work item registers per-prompt cancel RPC, interrupts ONLY that prompt, and writes completed manifest
    run_id = "88888888-8888-4888-8888-888888888888"
    task = asyncio.create_task(worker._do_work_item({"prompt_id": run_id, "prompt": PROMPT, "user_token": token}))
    await started.wait()
    cancel_key = f"spellsource-art.{run_id}.cancel"
    assert cancel_key in registered
    assert await registered[cancel_key]() is True
    assert interrupt_called == [True]
    release.set()
    reply = await task
    assert cancel_key not in registered
    assert reply["outputs"]["save"]["images"][0]["filename"] == "out.png"
    saved = read_prompt_manifest(run_id)
    assert saved is not None and saved["status"] == "completed" and saved["owner"] == "alice"

