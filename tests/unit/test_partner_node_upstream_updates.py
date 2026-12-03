"""Focused coverage for partner-node behavior changed by upstream merges."""

import pytest

from comfy_api_nodes import nodes_anthropic, nodes_bytedance, nodes_openrouter, nodes_runway
from comfy_api_nodes.apis.anthropic import AnthropicMessagesResponse


def _schema_input(node, input_id):
    return next(schema_input for schema_input in node.define_schema().inputs if schema_input.id == input_id)


def test_new_claude_models_expose_expected_thinking_controls():
    assert nodes_anthropic.CLAUDE_MODELS["Opus 4.8"] == "claude-opus-4-8"
    assert nodes_anthropic.CLAUDE_MODELS["Fable 5"] == "claude-fable-5"
    assert nodes_anthropic.CLAUDE_MODELS["Sonnet 5"] == "claude-sonnet-5"

    sonnet_inputs = {
        schema_input.id: schema_input
        for schema_input in nodes_anthropic._claude_model_inputs("Sonnet 5")
    }
    assert "temperature" not in sonnet_inputs
    assert sonnet_inputs["reasoning_effort"].options == ["off", "low", "medium", "high", "xhigh", "max"]

    fable_inputs = {
        schema_input.id: schema_input
        for schema_input in nodes_anthropic._claude_model_inputs("Fable 5")
    }
    assert "temperature" not in fable_inputs
    assert fable_inputs["reasoning_effort"].options == ["low", "medium", "high", "xhigh", "max"]

    assert nodes_anthropic.CLAUDE_MODELS["Fable 5.1"] == "claude-fable-5-1"
    fable51_inputs = {
        schema_input.id: schema_input
        for schema_input in nodes_anthropic._claude_model_inputs("Fable 5.1")
    }
    assert "temperature" not in fable51_inputs
    assert fable51_inputs["reasoning_effort"].options == ["low", "medium", "high", "xhigh", "max"]


@pytest.mark.asyncio
async def test_claude_refusal_is_reported_as_an_actionable_error(monkeypatch):
    async def refuse(*_args, **_kwargs):
        return AnthropicMessagesResponse(stop_reason="refusal")

    monkeypatch.setattr(nodes_anthropic, "router_op", refuse)

    with pytest.raises(ValueError, match="declined to answer"):
        await nodes_anthropic.ClaudeNode.execute(
            prompt="test prompt",
            model={"model": "Sonnet 5", "reasoning_effort": "off"},
            seed=0,
        )


def test_seed_audio_schema_defaults_to_multilingual_model():
    model_input = _schema_input(nodes_bytedance.ByteDanceSeedAudioNode, "model")

    assert model_input.optional is True
    assert model_input.default == "seed-audio-1.0-multilingual"
    assert model_input.options == ["seed-audio-1.0-multilingual", "seed-audio-1.0"]


@pytest.mark.asyncio
async def test_seed_audio_selected_model_is_sent_in_request(monkeypatch):
    captured = {}

    async def capture_request(*_args, **kwargs):
        captured["request"] = kwargs["data"]
        return nodes_bytedance.SeedAudioResponse(code=0, message="test", audio=None)

    monkeypatch.setattr(nodes_bytedance, "sync_op", capture_request)

    with pytest.raises(Exception, match="returned no audio"):
        await nodes_bytedance.ByteDanceSeedAudioNode.execute(
            text_prompt="test prompt",
            reference_mode={"reference_mode": nodes_bytedance.MODE_TEXT},
            sample_rate="24000",
            speech_rate=0,
            loudness_rate=0,
            pitch_rate=0,
            seed=42,
            model="seed-audio-1.0-multilingual",
        )

    assert captured["request"].model == "seed-audio-1.0-multilingual"


def test_openrouter_new_models_use_authoritative_gateway_billing():
    slugs = {spec.slug for spec in nodes_openrouter.MODELS}

    assert "openai/gpt-5.6-sol-pro" in slugs
    assert "google/gemini-3.5-flash" in slugs
    assert "deepseek/deepseek-v4-pro" in slugs
    # Pricing is now supplied by the gateway's X-Comfy-Credits-Used header;
    # the old client-side 1.43 multiplier must not be reintroduced.
    assert not hasattr(nodes_openrouter, "_calculate_price")


@pytest.mark.asyncio
async def test_runway_extension_registers_current_nodes():
    nodes = await nodes_runway.RunwayExtension().get_node_list()
    node_ids = {node.define_schema().node_id for node in nodes}
    assert "RunwayImageToVideoNodeGen4" in node_ids
    assert node_ids.isdisjoint({"RunwayImageToVideoNodeGen3a", "RunwayFirstLastFrameNode"})
