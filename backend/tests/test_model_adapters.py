"""两种模型协议共用配置与连接逻辑后的传输回归。"""

import json

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import ValidationError

from app.core.tokens import DEFAULT_TOKENIZER_FILE, estimate_tokens
from app.models import ModelRequest, ModelResponse, ModelStreamChunk
from app.models.config import ModelConfig, ModelProfile
from app.models.providers import OpenAICompatibleAdapter, OpenAIResponsesAdapter


@pytest.mark.parametrize("wire_api", ["chat_completions", "responses"])
def test_profile_keeps_runtime_settings_and_tokenizer_override(wire_api, tmp_path):
    settings = ModelConfig(
        wire_api=wire_api, model="example", base_url="https://models.test/v1", api_key="test",
        temperature=0.4, timeout_seconds=12, context_window_tokens=100000,
        supports_stream=False, supports_tools=False, supports_json_object=False, supports_json_schema=True,
        reasoning_efforts=["low", "high"], default_reasoning_effort="high",
        completion_review_extra_body={"review": True},
    )
    values = settings.model_dump()
    values["tokenizer_file"] = None
    profile = ModelProfile(id="model", label="model", **values)
    assert profile.as_config().model_dump() == settings.model_dump()
    alternate = tmp_path / "tokenizer.json"
    assert profile.as_config(tokenizer_file=alternate).tokenizer_file == alternate
    profile.tokenizer_file = DEFAULT_TOKENIZER_FILE
    assert profile.as_config(tokenizer_file=alternate).tokenizer_file == DEFAULT_TOKENIZER_FILE
    with pytest.raises(ValidationError):
        ModelProfile(id="model", label="model", model="example", reasoning_efforts=["low"], default_reasoning_effort="high")


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_type", [OpenAICompatibleAdapter, OpenAIResponsesAdapter])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("supports_stream", [False, True])
async def test_model_wire_protocol_and_fallback(adapter_type, stream, supports_stream):
    config = ModelConfig(model="example", supports_stream=supports_stream, reasoning_efforts=["low"],
                         default_reasoning_effort="low", timeout_seconds=12)
    adapter = adapter_type(config)
    assert adapter.count_tokens("道路 300 metres") == estimate_tokens("道路 300 metres")
    assert adapter.minimum_reasoning_effort == "low"
    assert adapter.timeout_seconds == 12
    await adapter.close()
    sent = []

    def transport(request):
        body = json.loads(request.content)
        sent.append((request.url.path, body))
        arguments = '{"distance":300}'
        if adapter_type is OpenAICompatibleAdapter:
            choice = {"index": 0, "message": {"role": "assistant", "content": None,
                      "tool_calls": [{"id": "call-1", "type": "function",
                                      "function": {"name": "vector__buffer", "arguments": arguments}}]},
                      "finish_reason": "tool_calls"}
            response = {"id": "reply", "object": "chat.completion", "created": 1, "model": "example",
                        "choices": [choice], "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25}}
            if body.get("stream"):
                events = [
                    {"id": "reply", "object": "chat.completion.chunk", "created": 1, "model": "example",
                     "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, **choice["message"]["tool_calls"][0]}]},
                                  "finish_reason": "tool_calls"}]},
                    {"id": "reply", "object": "chat.completion.chunk", "created": 1, "model": "example",
                     "choices": [], "usage": response["usage"]},
                ]
        else:
            item = {"id": "fc", "call_id": "call-1", "type": "function_call",
                    "name": "vector__buffer", "arguments": arguments, "status": "completed"}
            response = {"id": "reply", "object": "response", "created_at": 1, "status": "completed",
                        "model": "example", "output": [item],
                        "usage": {"input_tokens": 20, "output_tokens": 5, "total_tokens": 25}}
            if body.get("stream"):
                events = [
                    {"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": item},
                    {"type": "response.completed", "sequence_number": 2, "response": response},
                ]
        if body.get("stream"):
            encoded = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, text=encoded, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=response)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    adapter.client = AsyncOpenAI(api_key="test", base_url="https://models.test/v1", http_client=http_client)
    request = ModelRequest(
        messages=[
            {"role": "user", "content": "Buffer."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "previous", "type": "function", "function": {"name": "vector.buffer", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "previous", "content": "{}"},
        ],
        tools=[{"type": "function", "function": {"name": "vector.buffer", "parameters": {"type": "object"}}}],
        max_tokens=80, timeout_seconds=9,
    )
    try:
        response = [chunk async for chunk in adapter.stream(request)][-1] if stream else await adapter.complete(request)
        assert response.tool_calls[0]["function"]["name"] == "vector.buffer"
        assert json.loads(response.tool_calls[0]["function"]["arguments"]) == {"distance": 300}
        assert response.input_tokens == 20 and response.output_tokens == 5
        if stream:
            assert response.done
        path, body = sent[0]
        assert len(sent) == 1 and bool(body.get("stream")) == (stream and supports_stream)
        if adapter_type is OpenAICompatibleAdapter:
            assert path.endswith("/chat/completions") and body["reasoning_effort"] == "low"
            assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "vector__buffer"
        else:
            assert path.endswith("/responses") and body["reasoning"]["effort"] == "low"
            assert body["input"][2]["type"] == "function_call"
        assert request.tools[0]["function"]["name"] == "vector.buffer"
    finally:
        await adapter.close()
    assert http_client.is_closed


def test_stream_chunk_retains_response_fields():
    response = ModelResponse(content="answer", input_tokens=20, output_tokens=5, model="example", finish_reason="stop")
    chunk = ModelStreamChunk(**response.model_dump(), done=True)
    assert chunk.model_dump(exclude={"done"}) == response.model_dump()
