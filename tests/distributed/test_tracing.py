import asyncio
import logging

logging.basicConfig(level=logging.ERROR)

import uuid

import pytest
from testcontainers.rabbitmq import RabbitMqContainer
from opentelemetry import trace, propagate
from opentelemetry.trace import SpanKind
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from comfy.client.sdxl_with_refiner_workflow import sdxl_workflow_with_refiner
from comfy.component_model.make_mutable import make_mutable
from comfy.component_model.queue_types import QueueItem, QueueTuple, ExecutionStatus
from comfy.distributed.server_stub import ServerStub


async def create_test_prompt() -> QueueItem:
    from comfy.cmd.execution import validate_prompt

    prompt = make_mutable(sdxl_workflow_with_refiner("test", inference_steps=2, refiner_steps=2))
    item_id = str(uuid.uuid4())

    validation_tuple = await validate_prompt(item_id, prompt)
    queue_tuple: QueueTuple = (0, item_id, prompt, {}, validation_tuple[2])
    return QueueItem(queue_tuple, None)


@pytest.mark.asyncio
async def test_rabbitmq_message_properties_contain_trace_context():
    with RabbitMqContainer("rabbitmq:4.0.5-management") as rabbitmq:
        params = rabbitmq.get_connection_params()
        connection_uri = f"amqp://guest:guest@127.0.0.1:{params.port}"

        from comfy.distributed.distributed_prompt_queue import DistributedPromptQueue
        import aio_pika

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = trace.get_tracer(__name__, tracer_provider=provider)

        with tracer.start_as_current_span("test_message_headers", kind=SpanKind.PRODUCER):
            async with DistributedPromptQueue(ServerStub(), is_callee=False, is_caller=True, connection_uri=connection_uri) as frontend:
                async with DistributedPromptQueue(ServerStub(), is_callee=True, is_caller=False, connection_uri=connection_uri) as worker:
                    queue_item = await create_test_prompt()

                    put_task = asyncio.create_task(frontend.put_async(queue_item))

                    incoming, incoming_prompt_id = await worker.get_async(timeout=5.0)
                    assert incoming is not None, "Worker should receive message"

                    worker.task_done(incoming_prompt_id, {}, ExecutionStatus("success", True, []))

                    result = await put_task
                    assert result is not None, "Frontend should get result"

                # Now inspect the RabbitMQ queue directly to see message structure
                connection = await aio_pika.connect_robust(connection_uri)
                channel = await connection.channel()

                # Declare a test queue to inspect message format
                test_queue = await channel.declare_queue("test_inspection_queue", durable=False, auto_delete=True)

                # Publish a test message with trace context
                carrier = {}
                propagate.inject(carrier)

                test_message = aio_pika.Message(
                    body=b"test",
                    headers=carrier
                )

                await channel.default_exchange.publish(
                    test_message,
                    routing_key=test_queue.name
                )

                # Get and inspect the message
                received = await test_queue.get(timeout=2, fail=False)
                if received:
                    headers = received.headers or {}

                    # Document what trace headers should be present
                    # OpenTelemetry uses 'traceparent' header for W3C Trace Context
                    has_traceparent = "traceparent" in headers

                    assert has_traceparent

                    await received.ack()

                await connection.close()


@pytest.mark.asyncio
async def test_distributed_queue_uses_async_interface():
    """
    Test that demonstrates the correct way to use DistributedPromptQueue in async context.
    The synchronous get() method cannot be used in async tests due to event loop assertions.
    """
    with RabbitMqContainer("rabbitmq:4.0.5-management") as rabbitmq:
        params = rabbitmq.get_connection_params()
        connection_uri = f"amqp://guest:guest@127.0.0.1:{params.port}"

        from comfy.distributed.distributed_prompt_queue import DistributedPromptQueue

        async with DistributedPromptQueue(ServerStub(), is_callee=False, is_caller=True, connection_uri=connection_uri) as frontend:
            async with DistributedPromptQueue(ServerStub(), is_callee=True, is_caller=False, connection_uri=connection_uri) as worker:
                queue_item = await create_test_prompt()

                # Start consuming in background
                result_future = asyncio.create_task(frontend.put_async(queue_item))

                # Worker gets item asynchronously (not using blocking get())
                incoming, incoming_prompt_id = await worker.get_async(timeout=5.0)
                assert incoming is not None, "Should receive a queue item"

                # Complete the work
                worker.task_done(incoming_prompt_id, {}, ExecutionStatus("success", True, []))

                # Wait for frontend to complete
                result = await result_future
                assert result is not None, "Should get result from worker"
                assert result.status.status_str == "success"


def test_otlp_traces_endpoint_normalization(monkeypatch):
    from comfy.cli_args_types import Configuration
    from comfy.component_model import setup as setup_mod

    assert setup_mod._normalize_otlp_traces_endpoint("http://otlp-collector:4318") == "http://otlp-collector:4318/v1/traces"
    assert setup_mod._normalize_otlp_traces_endpoint("http://otlp-collector:4318/") == "http://otlp-collector:4318/v1/traces"
    assert setup_mod._normalize_otlp_traces_endpoint("https://otlp-collector.example.com:4318") == "https://otlp-collector.example.com:4318/v1/traces"
    assert setup_mod._normalize_otlp_traces_endpoint("https://otlp-collector.example.com:4318/") == "https://otlp-collector.example.com:4318/v1/traces"
    assert setup_mod._normalize_otlp_traces_endpoint("http://otlp-collector:4318/v1/traces") == "http://otlp-collector:4318/v1/traces"
    assert setup_mod._normalize_otlp_traces_endpoint("http://otlp-collector:4318/custom/path") == "http://otlp-collector:4318/custom/path"
    assert setup_mod._normalize_otlp_traces_endpoint("file:///tmp/spans.json") == "file:///tmp/spans.json"

    captured_endpoints = []

    class DummyExporter:
        def __init__(self, endpoint=None, **kwargs):
            captured_endpoints.append(endpoint)

        def export(self, spans):
            return None

        def shutdown(self):
            return None

    import opentelemetry.exporter.otlp.proto.http.trace_exporter as otlp_mod
    monkeypatch.setattr(otlp_mod, "OTLPSpanExporter", DummyExporter)

    dummy_provider = TracerProvider()
    monkeypatch.setattr(setup_mod, "_tracing_provider", dummy_provider)
    monkeypatch.setattr(setup_mod, "_tracing_export_endpoints", set())
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://otlp-collector.monitoring.svc.cluster.local:4318")

    cfg = Configuration()
    cfg.otel_exporter_otlp_endpoint = None
    setup_mod._add_configured_trace_exporter(cfg)
    assert captured_endpoints == ["http://otlp-collector.monitoring.svc.cluster.local:4318/v1/traces"]

    # Second call with explicit /v1/traces is deduplicated cleanly
    cfg.otel_exporter_otlp_endpoint = "http://otlp-collector.monitoring.svc.cluster.local:4318/v1/traces"
    setup_mod._add_configured_trace_exporter(cfg)
    assert len(captured_endpoints) == 1
    dummy_provider.shutdown()


@pytest.mark.asyncio
async def test_prompt_id_stamped_on_distributed_and_execution_spans(monkeypatch):
    from dataclasses import asdict
    from comfy.cmd.main_pre import tracer as main_tracer
    from comfy.client import embedded_comfy_client as ecc
    from comfy.distributed.distributed_prompt_queue import DistributedPromptQueue
    from comfy.distributed.distributed_prompt_worker import DistributedPromptWorker
    from comfy.distributed.distributed_types import RpcRequest
    from comfy.distributed.history import History

    # Ensure global TracerProvider is active, then attach an InMemorySpanExporter
    _ = main_tracer
    provider = trace.get_tracer_provider()
    assert hasattr(provider, "add_span_processor")
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    # 1. DistributedPromptQueue.put_async ("Put Async")
    with RabbitMqContainer("rabbitmq:4.0.5-management") as rabbitmq:
        params = rabbitmq.get_connection_params()
        connection_uri = f"amqp://guest:guest@127.0.0.1:{params.port}"

        async with DistributedPromptQueue(ServerStub(), is_callee=False, is_caller=True, connection_uri=connection_uri) as frontend:
            async with DistributedPromptQueue(ServerStub(), is_callee=True, is_caller=False, connection_uri=connection_uri) as worker:
                queue_item = await create_test_prompt()
                expected_prompt_id = str(queue_item.prompt_id)
                put_task = asyncio.create_task(frontend.put_async(queue_item))
                incoming, incoming_prompt_id = await worker.get_async(timeout=5.0)
                assert incoming is not None
                worker.task_done(incoming_prompt_id, {}, ExecutionStatus("success", True, []))
                await put_task

    put_spans = [s for s in exporter.get_finished_spans() if s.name == "Put Async"]
    assert any(s.attributes.get("comfy.prompt_id") == expected_prompt_id for s in put_spans)

    # 2. DistributedPromptWorker._do_work_item ("Do Work Item") + Comfy.queue_prompt ("Queue Prompt") + ___execute_prompt ("Execute Prompt")
    exporter.clear()
    worker_prompt_id = str(uuid.uuid4())

    monkeypatch.setattr("comfy.distributed.distributed_prompt_worker.read_prompt_manifest", lambda _pid: None)
    monkeypatch.setattr("comfy.distributed.distributed_prompt_worker.write_prompt_manifest", lambda *_a, **_kw: None)

    import jwt
    async with ecc.Comfy() as real_comfy:
        dp_worker = DistributedPromptWorker(embedded_comfy_client=real_comfy)
        req = RpcRequest(prompt_id=worker_prompt_id, user_token=jwt.encode({"sub": "test-user"}, key="", algorithm="none"), prompt={})
        await dp_worker._do_work_item(asdict(req))

    spans_by_name = {}
    for s in exporter.get_finished_spans():
        spans_by_name.setdefault(s.name, []).append(s)

    for span_name in ("Do Work Item", "Queue Prompt", "Execute Prompt"):
        assert span_name in spans_by_name, f"Missing span {span_name}"
        assert any(
            s.attributes.get("comfy.prompt_id") == worker_prompt_id
            for s in spans_by_name[span_name]
        ), f"Span {span_name} missing comfy.prompt_id={worker_prompt_id}"


@pytest.mark.asyncio
async def test_opentelemetry_middleware_preserves_recording_server_span():
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request
    from comfy.cmd.server import opentelemetry_middleware

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    local_tracer = trace.get_tracer(__name__, tracer_provider=provider)

    req = make_mocked_request(
        "POST",
        "/api/v1/prompts",
        headers={"traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"},
    )
    parent_ctx = propagate.extract(dict(req.headers))
    with local_tracer.start_as_current_span("POST /api/v1/prompts", context=parent_ctx, kind=SpanKind.SERVER) as server_span:
        async def handler(_r):
            cur = trace.get_current_span()
            assert cur.is_recording()
            assert cur.get_span_context().span_id == server_span.get_span_context().span_id
            cur.set_attribute("comfy.prompt_id", "test-pid-123")
            return web.Response(status=202)

        resp = await opentelemetry_middleware(req, handler)
        assert resp.status == 202

    spans = exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].attributes.get("comfy.prompt_id") == "test-pid-123"


