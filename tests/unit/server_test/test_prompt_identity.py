import asyncio
import json
import time
from types import SimpleNamespace

import jwt
import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric import rsa

from comfy.auth.permissions import create_identity_middleware
from comfy.cmd import execution
from comfy.cmd.server import PromptServer
from comfy.component_model.queue_types import ExecutionStatus, TaskInvocation
from comfy.distributed.history import History
from comfy.execution_context import context_configuration
from comfy.cli_args import default_configuration

ISSUER = 'https://login.example/realms/test'
AUDIENCE = 'comfyui'
KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PROMPT = {'1': {'class_type': 'Test', 'inputs': {}}}
ASYNC = {'Prefer': 'respond-async'}


def signed(sub, key=KEY, **claims):
    claims = {'sub': sub, 'iss': ISSUER, 'aud': AUDIENCE, 'exp': time.time() + 60, **claims}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, key, algorithm='RS256', headers={'kid': 'k1'})


def unsigned(sub):
    return jwt.encode({'sub': sub}, key='', algorithm='none')


def bearer(token):
    return {'Authorization': f'Bearer {token}'}


class HeldQueue:
    """Holds each prompt until the test releases it."""

    def __init__(self):
        self.history = History()
        self.release = asyncio.Event()
        self.items = []

    def size(self):
        return 0

    def get_tasks_remaining(self):
        return 0

    def get_history(self, prompt_id=None):
        return self.history.copy(prompt_id=prompt_id)

    async def put_async(self, item):
        self.items.append(item)
        await self.release.wait()
        result = TaskInvocation(item.prompt_id, {'1': {'text': ['private']}}, ExecutionStatus('success', True, []))
        self.history.put(item, result.outputs, result.status)
        return result


@pytest_asyncio.fixture
async def jwks_url():
    key = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(KEY.public_key()))

    async def keys(_):
        return web.json_response({'keys': [{**key, 'kid': 'k1', 'use': 'sig', 'alg': 'RS256'}]})

    app = web.Application()
    app.router.add_get('/keys', keys)
    async with TestServer(app) as server:
        yield str(server.make_url('/keys'))


def make_server(monkeypatch, **options):
    async def valid(*_):
        return True, None, ['1'], {}

    monkeypatch.setattr(execution, 'validate_prompt', valid)
    configuration = default_configuration()
    configuration.update(options)
    with context_configuration(configuration):
        server = PromptServer(asyncio.get_running_loop())
    server.prompt_queue = HeldQueue()
    paths = ('/ws', '/health', '/prompt', '/history', '/api/v1/prompts', '/api/v1/prompts/{prompt_id}', '/api/v1/prompts/{prompt_id}/events')
    server.app.add_routes([route for route in server.routes if route.path in paths])
    return server


@pytest_asyncio.fixture
async def verified(monkeypatch, jwks_url):
    server = make_server(monkeypatch, auth_jwks_url=jwks_url, auth_issuer=ISSUER, auth_audience=AUDIENCE)
    async with TestClient(TestServer(server.app)) as client:
        yield SimpleNamespace(client=client, server=server, queue=server.prompt_queue)


@pytest_asyncio.fixture
async def unverified(monkeypatch):
    server = make_server(monkeypatch)
    async with TestClient(TestServer(server.app)) as client:
        yield SimpleNamespace(client=client, server=server, queue=server.prompt_queue)


async def submit(env, headers=None):
    response = await env.client.post('/api/v1/prompts', json=PROMPT, headers={**ASYNC, **(headers or {})})
    assert response.status == 202
    await asyncio.sleep(0)
    return (await response.json())['prompt_id']


def parse(text):
    blocks = [block.split('\n') for block in text.split('\n\n') if block.startswith('event: ')]
    return [(block[0][7:], json.loads(block[1][6:])) for block in blocks]


@pytest.mark.asyncio
async def test_sub_becomes_the_client_id(verified):
    await submit(verified, bearer(signed('alice')))
    extra_data = verified.queue.items[0].extra_data
    assert extra_data['client_id'] == 'alice'
    assert 'token' not in extra_data


@pytest.mark.asyncio
async def test_sub_is_attributed_without_a_key_set(unverified):
    await submit(unverified, bearer(unsigned('alice')))
    await submit(unverified)
    await submit(unverified, bearer('opaque'))
    assert [item.extra_data.get('client_id') for item in unverified.queue.items] == ['alice', None, None]


@pytest.mark.asyncio
@pytest.mark.parametrize('token', [
    '', 'opaque', unsigned('alice'),
    signed('alice', key=rsa.generate_private_key(public_exponent=65537, key_size=2048)),
    signed('alice', exp=time.time() - 60),
    signed('alice', exp=None),
    signed('alice', iss='https://elsewhere.example'),
    signed('alice', aud='account'),
    signed(None),
], ids=['none', 'opaque', 'unsigned', 'other-key', 'expired', 'no-expiry', 'issuer', 'audience', 'no-sub'])
@pytest.mark.parametrize('method,path', [('POST', '/api/v1/prompts'), ('POST', '/prompt'), ('GET', '/history'), ('GET', '/ws')])
async def test_invalid_tokens_are_refused(verified, token, method, path):
    response = await verified.client.request(method, path, json=PROMPT, headers=bearer(token))
    assert response.status == 401
    assert verified.queue.items == []


@pytest.mark.asyncio
async def test_health_needs_no_token(verified):
    assert (await verified.client.get('/health')).status == 200


@pytest.mark.asyncio
async def test_prompt_route_cannot_name_another_user(verified):
    verified.queue.put = verified.queue.items.append
    body = {'prompt': PROMPT, 'client_id': 'bob', 'extra_data': {'client_id': 'bob', 'token': unsigned('bob')}}
    response = await verified.client.post('/prompt', json=body, headers=bearer(signed('alice')))
    assert response.status == 200
    extra_data = verified.queue.items[0].extra_data
    assert extra_data['client_id'] == 'alice'
    assert 'token' not in extra_data


@pytest.mark.asyncio
async def test_websocket_uses_the_verified_user(verified):
    async with verified.client.ws_connect('/ws?clientId=bob', headers=bearer(signed('alice'))) as socket:
        assert (await socket.receive_json())['data']['sid'] == 'alice'


@pytest.mark.asyncio
async def test_only_the_owner_reads_a_prompt(verified):
    alice, bob = bearer(signed('alice')), bearer(signed('bob'))
    prompt_id = await submit(verified, alice)
    path = f'/api/v1/prompts/{prompt_id}'
    assert (await verified.client.get(path, headers=alice)).status == 204
    assert (await verified.client.get(path, headers=bob)).status == 404
    assert (await verified.client.get(f'{path}/events', headers=bob)).status == 404

    verified.queue.release.set()
    await asyncio.gather(*verified.server.background_tasks.values())
    await asyncio.sleep(0)
    response = await verified.client.get(path, headers=alice)
    assert response.status == 200
    assert 'private' in await response.text()
    for denied in (path, f'{path}/events', '/api/v1/prompts'):
        assert (await verified.client.get(denied, headers=bob)).status == 404
    assert (await verified.client.get('/api/v1/prompts', headers=alice)).status == 200


@pytest.mark.asyncio
async def test_events_replay_the_current_state_and_then_finish(verified):
    alice = bearer(signed('alice'))
    prompt_id = await submit(verified, alice)
    other_id = await submit(verified, alice)
    server = verified.server
    await server.send('execution_start', {'prompt_id': prompt_id}, 'alice')
    for value in (1, 2):
        await server.send('progress_state', {'prompt_id': prompt_id, 'nodes': {'1': {'value': value, 'max': 4}}}, 'alice')
    await server.send('progress_state', {'prompt_id': other_id, 'nodes': {}}, 'alice')
    await server.send('executed', {'prompt_id': prompt_id, 'output': 'private'}, 'alice')

    response = await verified.client.get(f'/api/v1/prompts/{prompt_id}/events', headers=alice)
    assert response.status == 200
    assert response.content_type == 'text/event-stream'
    late = asyncio.create_task(response.text())
    await asyncio.sleep(0.05)
    await server.send('progress_state', {'prompt_id': prompt_id, 'nodes': {'1': {'value': 4, 'max': 4}}}, 'alice')
    await asyncio.sleep(0.05)
    verified.queue.release.set()
    events = parse(await asyncio.wait_for(late, 5))
    assert [event for event, _ in events] == ['execution_start', 'progress_state', 'progress_state', 'finished']
    assert [data['nodes']['1']['value'] for event, data in events if event == 'progress_state'] == [2, 4]
    assert events[-1][1] == {'prompt_id': prompt_id, 'status': 'success'}
    assert server.prompt_events == {}

    again = await verified.client.get(f'/api/v1/prompts/{prompt_id}/events', headers=alice)
    assert parse(await again.text()) == [('finished', {'prompt_id': prompt_id, 'status': 'success'})]


def test_verification_needs_an_issuer_and_audience():
    with pytest.raises(ValueError):
        create_identity_middleware('https://login.example/keys', ISSUER, None)
