"""Requests must not reach files outside the directories ComfyUI serves."""

import asyncio

import aiohttp
import pytest
import pytest_asyncio
from aiohttp.test_utils import TestClient, TestServer

from comfy.cmd import folder_paths
from comfy.cmd.server import PromptServer


@pytest_asyncio.fixture
async def client(tmp_path, monkeypatch):
    root = tmp_path / 'output'
    (root / 'sub').mkdir(parents=True)
    (root / 'sub' / 'inside.txt').write_text('inside')
    (tmp_path / 'secret.txt').write_text('secret')
    (tmp_path / 'output-sibling').mkdir()
    (tmp_path / 'output-sibling' / 'secret.txt').write_text('secret')
    (root / 'link.txt').symlink_to(tmp_path / 'secret.txt')
    monkeypatch.setattr(folder_paths, 'get_directory_by_type', lambda _: str(root))
    monkeypatch.setattr(folder_paths, 'get_input_directory', lambda: str(root))
    server = PromptServer(asyncio.get_running_loop())
    server.prompt_queue = type('Queue', (), {'size': lambda self: 0})()
    server.app.add_routes([route for route in server.routes if route.path in ('/view', '/api/v1/prompts')])
    async with TestClient(TestServer(server.app)) as client:
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize('params', [
    {'filename': '../secret.txt'},
    {'filename': 'secret.txt', 'subfolder': '..'},
    {'filename': 'secret.txt', 'subfolder': 'sub/../..'},
    {'filename': 'secret.txt', 'subfolder': '..\\'},
    {'filename': '../output-sibling/secret.txt'},
    {'filename': '../secret.txt', 'type': 'input'},
    {'filename': '../secret.txt [output]'},
    {'filename': 'link.txt'},
])
async def test_view_refuses_paths_outside_the_directory(client, params, monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, 'get_output_directory', lambda: str(tmp_path / 'output'))
    response = await client.get('/view', params=params)
    assert response.status == 403
    assert 'secret' not in await response.text()


@pytest.mark.asyncio
@pytest.mark.parametrize('params', [
    {'filename': 'inside.txt', 'subfolder': 'sub'},
    {'filename': 'sub/inside.txt'},
    {'filename': 'inside.txt', 'subfolder': 'sub/../sub'},
])
async def test_view_serves_files_inside_the_directory(client, params):
    response = await client.get('/view', params=params)
    assert response.status == 200
    assert await response.text() == 'inside'


@pytest.mark.asyncio
@pytest.mark.parametrize('filename,written', [('../escaped.txt', False), ('kept.txt', True)])
async def test_multipart_upload_stays_in_the_input_directory(client, tmp_path, filename, written):
    with aiohttp.MultipartWriter('form-data') as body:
        part = body.append(b'data', {'Content-Type': 'application/octet-stream'})
        part.set_content_disposition('form-data', quote_fields=False, name='file', filename=filename)
        content_type = f'multipart/form-data+respond-async; boundary={body.boundary}'
        response = await client.post('/api/v1/prompts', data=body, headers={'Content-Type': content_type})
    assert response.status == 400
    assert not (tmp_path / 'escaped.txt').exists()
    assert (tmp_path / 'output' / 'kept.txt').exists() == written
