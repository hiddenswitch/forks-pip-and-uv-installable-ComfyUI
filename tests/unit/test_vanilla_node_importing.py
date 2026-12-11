from __future__ import annotations

from comfy.nodes.vanilla_node_importing import _PromptServerStub


def test_prompt_server_stub_has_app_router_shape():
    stub = _PromptServerStub()

    assert stub.app.router.frozen is True
    stub.app.add_routes([])


def test_prompt_server_stub_declares_that_it_serves_custom_node_web_files():
    # Without this, custom nodes take the server for an old ComfyUI and link
    # their web files into the installed package.
    assert "custom_nodes_from_web" in _PromptServerStub().supports
