"""OpenAI Responses API 适配器。"""

from __future__ import annotations

import asyncio
from typing import Any

from app.models.adapter import ModelRequest, ModelResponse, ModelStreamChunk
from app.models.config import ModelConfig

from .common import (
    OpenAIAdapter,
    alias_tools,
    capability,
    provider_tool_name,
    reasoning_effort,
    restore_tool_names,
)


class OpenAIResponsesAdapter(OpenAIAdapter):
    """在 GeoAgent 的模型协议与 Responses API 之间转换。"""

    def __init__(self, config: ModelConfig) -> None:
        if not config.model or not config.model.strip():
            raise ValueError("Responses API 需要填写模型名称。")
        super().__init__(config)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        kwargs, alias_to_name = _response_request(self, request)
        timeout = request.timeout_seconds if request.timeout_seconds is not None else self.config.timeout_seconds
        async with asyncio.timeout(timeout):
            response = await self.client.responses.create(**kwargs, timeout=timeout)
        return _model_response(response, alias_to_name)

    async def stream(self, request: ModelRequest):
        if not capability(self, "supports_stream", True):
            async for chunk in super().stream(request):
                yield chunk
            return

        kwargs, alias_to_name = _response_request(self, request)
        pending_calls: dict[int, dict[str, Any]] = {}
        terminal_sent = False
        timeout = request.timeout_seconds if request.timeout_seconds is not None else self.config.timeout_seconds
        async with asyncio.timeout(timeout):
            stream = await self.client.responses.create(**kwargs, stream=True, timeout=timeout)
            try:
                async for event in stream:
                    event_type = getattr(event, "type", "")
                    if event_type == "response.output_text.delta":
                        delta = getattr(event, "delta", "")
                        if delta:
                            yield ModelStreamChunk(content=delta)
                    elif event_type == "response.output_item.added":
                        item = getattr(event, "item", None)
                        if getattr(item, "type", None) == "function_call":
                            pending_calls[getattr(event, "output_index", len(pending_calls))] = _tool_call(item)
                    elif event_type == "response.function_call_arguments.delta":
                        index = getattr(event, "output_index", len(pending_calls))
                        call = pending_calls.setdefault(index, _empty_tool_call(getattr(event, "item_id", "")))
                        call["function"]["arguments"] += getattr(event, "delta", "")
                    elif event_type == "response.function_call_arguments.done":
                        index = getattr(event, "output_index", len(pending_calls))
                        call = pending_calls.setdefault(index, _empty_tool_call(getattr(event, "item_id", "")))
                        call["function"]["name"] = getattr(event, "name", "")
                        call["function"]["arguments"] = getattr(event, "arguments", "")
                    elif event_type in {"response.completed", "response.incomplete"}:
                        response = getattr(event, "response")
                        result = _model_response(response, alias_to_name, content="")
                        yield ModelStreamChunk(**result.model_dump(), done=True)
                        terminal_sent = True
                        break
                    elif event_type in {"response.failed", "error"}:
                        raise RuntimeError(_response_error(event))
            finally:
                await stream.close()

        if not terminal_sent:
            yield ModelStreamChunk(
                tool_calls=restore_tool_names([pending_calls[index] for index in sorted(pending_calls)], alias_to_name),
                done=True,
            )

def _response_request(adapter: OpenAIResponsesAdapter, request: ModelRequest) -> tuple[dict[str, Any], dict[str, str]]:
    tools, name_to_alias, alias_to_name = _response_tools(request.tools)
    effort = reasoning_effort(adapter.config, request)
    kwargs: dict[str, Any] = {
        "model": adapter.config.model,
        "input": _response_input(request.messages, name_to_alias),
        "max_output_tokens": request.max_tokens,
    }
    if request.extra_body is not None:
        kwargs["extra_body"] = request.extra_body
    if tools and capability(adapter, "supports_tools", True):
        kwargs["tools"] = tools
    if request.response_format and (
        capability(adapter, "supports_json_object", True)
        or capability(adapter, "supports_json_schema", False)
    ):
        kwargs["text"] = {"format": request.response_format}
    if effort:
        kwargs["reasoning"] = {"effort": effort}
    else:
        kwargs["temperature"] = request.temperature if request.temperature is not None else adapter.config.temperature
    return kwargs, alias_to_name


def _response_tools(tools: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    tools, names, aliases = alias_tools(tools)
    converted: list[dict[str, Any]] = []
    for tool in tools:
        function = tool.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            continue
        converted.append({
            "type": "function",
            "name": function["name"],
            "description": function.get("description"),
            "parameters": function.get("parameters", {}),
            "strict": function.get("strict"),
        })
    return converted, names, aliases


def _response_input(messages: list[dict[str, Any]], name_to_alias: dict[str, str]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        if role == "tool":
            converted.append({
                "type": "function_call_output",
                "call_id": message.get("tool_call_id", ""),
                "output": message.get("content", ""),
            })
            continue
        converted.append({"role": role, "content": message.get("content", "")})
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") if isinstance(call, dict) else None
                if not isinstance(function, dict):
                    continue
                name = str(function.get("name") or "")
                converted.append({
                    "type": "function_call",
                    "call_id": call.get("id", ""),
                    "name": name_to_alias.get(name) or provider_tool_name(name),
                    "arguments": function.get("arguments", ""),
                })
    return converted


def _model_response(response: Any, alias_to_name: dict[str, str], *, content: str | None = None) -> ModelResponse:
    tool_calls = [
        _tool_call(item)
        for item in getattr(response, "output", [])
        if getattr(item, "type", None) == "function_call"
    ]
    usage = getattr(response, "usage", None)
    return ModelResponse(
        content=getattr(response, "output_text", "") if content is None else content,
        tool_calls=restore_tool_names(tool_calls, alias_to_name),
        input_tokens=getattr(usage, "input_tokens", None),
        output_tokens=getattr(usage, "output_tokens", None),
        model=getattr(response, "model", None),
        finish_reason=_finish_reason(response, tool_calls),
    )


def _tool_call(item: Any) -> dict[str, Any]:
    return {
        "id": getattr(item, "call_id", ""),
        "type": "function",
        "function": {
            "name": getattr(item, "name", ""),
            "arguments": getattr(item, "arguments", ""),
        },
    }


def _empty_tool_call(call_id: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "", "arguments": ""}}


def _finish_reason(response: Any, tool_calls: list[dict[str, Any]]) -> str | None:
    if tool_calls:
        return "tool_calls"
    status = getattr(response, "status", None)
    if status == "completed":
        return "stop"
    details = getattr(response, "incomplete_details", None)
    reason = getattr(details, "reason", None)
    return "length" if reason == "max_output_tokens" else reason or status


def _response_error(event: Any) -> str:
    response = getattr(event, "response", None)
    error = getattr(response, "error", None) or getattr(event, "error", None)
    return getattr(error, "message", None) or getattr(event, "message", None) or "Responses API 调用失败"
