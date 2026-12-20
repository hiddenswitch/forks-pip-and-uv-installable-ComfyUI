from ..cmd.main_pre import tracer

import asyncio
import logging
from asyncio import AbstractEventLoop
from contextlib import AsyncExitStack
from dataclasses import asdict
from typing import Optional

from aio_pika import connect_robust
from aio_pika.patterns import JsonRPC
from aiohttp import web
from aiormq import AMQPConnectionError
from opentelemetry import trace
from .executors import ContextVarExecutor
from .distributed_progress import DistributedExecutorToClientProgress
from .distributed_types import RpcRequest, RpcReply
from .process_pool_executor import ProcessPoolExecutor
from ..client.embedded_comfy_client import Comfy
from ..component_model.prompt_manifest import read_prompt_manifest, write_prompt_manifest
from ..component_model.queue_types import ExecutionStatus
from ..component_model.sensitive_data import redact_uri
from ..execution_context import current_execution_context

logger = logging.getLogger(__name__)

class DistributedPromptWorker:
    """
    A distributed prompt worker.
    """

    def __init__(self, embedded_comfy_client: Optional[Comfy] = None,
                 connection_uri: str = "amqp://localhost:5672/",
                 queue_name: str = "comfyui",
                 health_check_port: int = 9090,
                 loop: Optional[AbstractEventLoop] = None,
                 executor: Optional[ContextVarExecutor | ProcessPoolExecutor] = None):
        self._rpc = None
        self._channel = None
        self._exit_stack = AsyncExitStack()
        self._queue_name = queue_name
        self._connection_uri = connection_uri
        self._loop = loop or asyncio.get_event_loop()
        self._executor = executor
        self._embedded_comfy_client = embedded_comfy_client
        self._health_check_port = health_check_port
        self._health_check_site: Optional[web.TCPSite] = None
        self._current_prompt_id: Optional[str] = None

    async def _health_check(self, request):
        if not hasattr(self, "_connection") or self._connection is None:
            return web.Response(text="UNHEALTHY: RabbitMQ connection is not established", status=503)

        is_healthy = await self._is_connection_healthy()
        if is_healthy:
            return web.Response(text="HEALTHY", status=200)
        else:
            return web.Response(text="UNHEALTHY: RabbitMQ connection is not healthy", status=503)

    async def _start_health_check_server(self):
        app = web.Application()
        app.router.add_get('/health', self._health_check)

        runner = web.AppRunner(app)
        await runner.setup()

        try:
            site = web.TCPSite(runner, port=self._health_check_port)
            await site.start()
            self._health_check_site = site
            logger.info(f"health check server started on port {self._health_check_port}")
        except OSError as e:
            if e.errno == 98:
                logger.warning(f"port {self._health_check_port} is already in use, health check disabled but starting anyway")
            else:
                logger.error(f"failed to start health check server with error {str(e)}, starting anyway")

    @tracer.start_as_current_span("Do Work Item")
    async def _do_work_item(self, request: dict) -> dict:
        if isinstance(request, dict) and request.get("prompt_id"):
            trace.get_current_span().set_attribute("comfy.prompt_id", str(request["prompt_id"]))
        await self.on_will_complete_work_item(request)
        try:
            request_obj = RpcRequest.from_dict(request)
        except Exception as e:
            request_dict_prompt_id_recovered = request["prompt_id"] \
                if request is not None and "prompt_id" in request else ""
            if request_dict_prompt_id_recovered:
                trace.get_current_span().set_attribute("comfy.prompt_id", str(request_dict_prompt_id_recovered))
            return asdict(RpcReply(request_dict_prompt_id_recovered, "", {},
                                   ExecutionStatus.from_exception(request_dict_prompt_id_recovered, e)))
        if request_obj.prompt_id:
            trace.get_current_span().set_attribute("comfy.prompt_id", str(request_obj.prompt_id))
        manifest = read_prompt_manifest(request_obj.prompt_id)
        if manifest is not None and manifest.get("status") == "cancelled":
            cancelled_status = ExecutionStatus("error", False, [("execution_interrupted", {"prompt_id": request_obj.prompt_id})])
            return asdict(RpcReply(request_obj.prompt_id, request_obj.user_token, {}, cancelled_status))

        cancel_queue_name = f"{self._queue_name}.{request_obj.prompt_id}.cancel"
        cancel_handler = None
        self._current_prompt_id = request_obj.prompt_id
        if self._rpc is not None:
            async def _handle_cancel() -> bool:
                if self._current_prompt_id == request_obj.prompt_id:
                    from .. import interruption
                    interruption.interrupt_current_processing()
                    return True
                return False

            cancel_handler = _handle_cancel
            try:
                await self._rpc.register(cancel_queue_name, cancel_handler)
            except Exception:
                cancel_handler = None

        reply: RpcReply
        try:
            output_dict = await self._embedded_comfy_client.queue_prompt(request_obj.prompt,
                                                                         request_obj.prompt_id,
                                                                         client_id=request_obj.user_id)
            status = self._embedded_comfy_client.history.get_status(request_obj.prompt_id)
            reply = RpcReply(request_obj.prompt_id, request_obj.user_token, output_dict, status)
            if status is not None and status.status_str == "error":
                write_prompt_manifest(request_obj.prompt_id, "error", owner=request_obj.user_id, error=status.as_dict())
            else:
                write_prompt_manifest(request_obj.prompt_id, "completed", owner=request_obj.user_id, outputs=output_dict)
        except Exception as e:
            status = self._embedded_comfy_client.history.get_status(request_obj.prompt_id) or ExecutionStatus.from_exception(request_obj.prompt_id, e)
            reply = RpcReply(request_obj.prompt_id, request_obj.user_token, {}, status)
            write_prompt_manifest(request_obj.prompt_id, "error", owner=request_obj.user_id, error=status.as_dict())
        finally:
            if self._current_prompt_id == request_obj.prompt_id:
                self._current_prompt_id = None
            if cancel_handler is not None and self._rpc is not None:
                try:
                    q = self._rpc.queues.get(cancel_handler)
                    await self._rpc.unregister(cancel_handler)
                    if q is not None:
                        await q.delete(if_unused=False, if_empty=False)
                except Exception:
                    pass

        await self.on_did_complete_work_item(request_obj, reply)
        return asdict(reply)

    async def _is_connection_healthy(self):
        if self._connection is None:
            return False

        return (
                not self._connection.is_closed
                and self._connection.connected.is_set()
                and await self._check_connection_ready()
        )

    async def _check_connection_ready(self):
        try:
            await asyncio.wait_for(self._connection.ready(), timeout=1.0)
            return True
        except asyncio.TimeoutError:
            return False

    @tracer.start_as_current_span("Initialize Prompt Worker")
    async def init(self):
        await self._exit_stack.__aenter__()
        await self._start_health_check_server()
        try:
            self._connection = await connect_robust(self._connection_uri, loop=self._loop)
        except AMQPConnectionError as connection_error:
            logger.error("failed to connect to broker uri=%s", redact_uri(self._connection_uri))
            raise connection_error
        self._channel = await self._connection.channel()
        await self._channel.set_qos(prefetch_count=1)
        self._rpc = await JsonRPC.create(channel=self._channel, auto_delete=True, durable=False)

        if self._embedded_comfy_client is None:
            self._embedded_comfy_client = Comfy(configuration=current_execution_context().configuration, progress_handler=DistributedExecutorToClientProgress(self._rpc, self._queue_name, self._loop), executor=self._executor)
        if not self._embedded_comfy_client.is_running:
            await self._exit_stack.enter_async_context(self._embedded_comfy_client)

        await self._rpc.register(self._queue_name, self._do_work_item)

    async def __aenter__(self) -> "DistributedPromptWorker":
        await self.init()
        return self

    async def _close(self):
        await self._rpc.close()
        await self._channel.close()
        await self._connection.close()
        if self._health_check_site:
            await self._health_check_site.stop()

    async def close(self):
        await self._close()
        await self._exit_stack.aclose()

    async def __aexit__(self, *args):
        await self._close()
        return await self._exit_stack.__aexit__(*args)

    async def on_did_complete_work_item(self, request: RpcRequest, reply: RpcReply):
        pass

    async def on_will_complete_work_item(self, request: dict):
        pass
