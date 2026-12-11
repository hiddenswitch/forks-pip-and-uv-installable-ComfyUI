import asyncio

import jwt
import pytest
from aio_pika import connect_robust
from aio_pika.exceptions import ChannelClosed
from testcontainers.rabbitmq import RabbitMqContainer

from comfy.component_model.queue_types import ExecutionStatus, QueueItem, QueueTuple
from comfy.distributed.distributed_progress import DistributedExecutorToClientProgress
from comfy.distributed.distributed_prompt_queue import DistributedPromptQueue
from comfy.distributed.server_stub import ServerStub

QUEUE = 'comfyui'


class Server(ServerStub):
    def __init__(self):
        super().__init__()
        self.client_id = None
        self.received = []

    def send_sync(self, event, data, sid=None):
        self.received.append((event, data, sid))


async def exists(connection, name):
    channel = await connection.channel()
    try:
        await channel.declare_queue(name, passive=True)
        await channel.close()
        return True
    except ChannelClosed:
        return False


@pytest.mark.asyncio
async def test_progress_reaches_the_submitter_and_leaves_no_queue_behind():
    with RabbitMqContainer('rabbitmq:4.0.5-management') as rabbitmq:
        uri = f'amqp://guest:guest@127.0.0.1:{rabbitmq.get_connection_params().port}'
        server = Server()
        tokens = []
        releases = {name: asyncio.Event() for name in ('a1', 'a2', 'anonymous')}
        async with DistributedPromptQueue(server, queue_name=QUEUE, connection_uri=uri, is_callee=False) as caller, \
                DistributedPromptQueue(None, queue_name=QUEUE, connection_uri=uri, is_caller=False, is_callee=False) as worker:
            progress = DistributedExecutorToClientProgress(worker._rpc, QUEUE, asyncio.get_running_loop())

            async def work(request):
                tokens.append(request['user_token'])
                user = jwt.decode(request['user_token'], options={'verify_signature': False})['sub']
                await progress.send('executing', {'node': '1', 'prompt_id': request['prompt_id']}, user)
                await releases[request['prompt_id']].wait()
                return {'prompt_id': request['prompt_id'], 'user_token': request['user_token'], 'outputs': {},
                        'execution_status': ExecutionStatus('success', True, [])}

            await worker._rpc.register(QUEUE, work)
            connection = await connect_robust(uri)
            alice = {'token': jwt.encode({'sub': 'alice', 'email': 'private'}, 'issuer-secret-issuer-secret-issuer', algorithm='HS256')}

            def submit(prompt_id, extra_data):
                item = QueueItem(QueueTuple(0, prompt_id, {}, extra_data, [], None), None)
                return asyncio.create_task(caller.put_async(item))

            tasks = {'a1': submit('a1', alice), 'a2': submit('a2', {'client_id': 'alice'}), 'anonymous': submit('anonymous', {})}
            async with asyncio.timeout(20):
                while sum(event == 'executing' for event, *_ in server.received) < 3:
                    await asyncio.sleep(0.05)
            assert {(data['prompt_id'], sid) for event, data, sid in server.received if event == 'executing'} == {
                ('a1', 'alice'), ('a2', 'alice'), ('anonymous', 'anonymous')}
            assert server.client_id is None
            assert all(set(jwt.decode(token, options={'verify_signature': False})) == {'sub'} for token in tokens)

            releases['a1'].set()
            await tasks['a1']
            assert await exists(connection, f'{QUEUE}.alice.progress')
            releases['a2'].set()
            releases['anonymous'].set()
            await asyncio.gather(*tasks.values())
            assert not await exists(connection, f'{QUEUE}.alice.progress')
            assert not await exists(connection, f'{QUEUE}.anonymous.progress')
            await connection.close()
