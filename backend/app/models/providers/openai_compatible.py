"""OpenAI-compatible Chat Completions Adapter。"""

from __future__ import annotations

import asyncio
import copy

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


class OpenAICompatibleAdapter(OpenAIAdapter):
    def __init__(self, config: ModelConfig) -> None:
        if not config.model or not config.model.strip():
            raise ValueError("OpenAI 兼容接口需要填写模型名称。")
        super().__init__(config)

    async def complete(self, request: ModelRequest) -> ModelResponse:
        kwargs, alias_to_name = _chat_request(self, request)
        timeout = request.timeout_seconds if request.timeout_seconds is not None else self.config.timeout_seconds
        async with asyncio.timeout(timeout):
            response = await self.client.chat.completions.create(**kwargs, timeout=timeout)
        message = response.choices[0].message
        tool_calls = restore_tool_names([call.model_dump() for call in (message.tool_calls or [])], alias_to_name)
        return ModelResponse(content=message.content or "", tool_calls=tool_calls, input_tokens=response.usage.prompt_tokens if response.usage else None, output_tokens=response.usage.completion_tokens if response.usage else None, model=response.model, finish_reason=response.choices[0].finish_reason)

    async def stream(self, request: ModelRequest):
        if not capability(self, "supports_stream", True):
            async for chunk in super().stream(request):
                yield chunk
            return
        tool_calls: dict[int, dict] = {}
        kwargs, alias_to_name = _chat_request(self, request)
        model = None
        input_tokens = None
        output_tokens = None
        finish_reason = None
        timeout = request.timeout_seconds if request.timeout_seconds is not None else self.config.timeout_seconds
        async with asyncio.timeout(timeout):
            stream = await self.client.chat.completions.create(
                **kwargs,
                stream=True,
                stream_options={"include_usage": True},
                timeout=timeout,
            )
            try:
                async for chunk in stream:
                    model = getattr(chunk, "model", None) or model
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        input_tokens = usage.prompt_tokens
                        output_tokens = usage.completion_tokens
                    if chunk.choices:
                        choice = chunk.choices[0]
                        finish_reason = getattr(choice, "finish_reason", None) or finish_reason
                        delta = choice.delta
                        content = delta.content or ""
                        if content:
                            yield ModelStreamChunk(content=content, model=model)
                        for raw_call in delta.tool_calls or []:
                            index = raw_call.index if raw_call.index is not None else len(tool_calls)
                            call = tool_calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                            if raw_call.id:
                                call["id"] = raw_call.id
                            if raw_call.type:
                                call["type"] = raw_call.type
                            if raw_call.function:
                                if raw_call.function.name:
                                    call["function"]["name"] += raw_call.function.name
                                if raw_call.function.arguments:
                                    call["function"]["arguments"] += raw_call.function.arguments
                    # include_usage 的统计包通常位于 finish_reason 之后，choices 为空。
                    # 正文即时推送，决策聚合到统计包或正常 EOF；仍受现有请求超时约束。
                    if finish_reason and usage is not None:
                        break
            finally:
                await stream.close()
        # 某些兼容服务没有发送 finish_reason，但正常关闭了流；仍然给上层
        # 一个明确 terminal chunk，兼容旧服务，同时不会把“正文已到齐”当作结束。
        yield ModelStreamChunk(
            tool_calls=restore_tool_names([tool_calls[index] for index in sorted(tool_calls)], alias_to_name),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
            finish_reason=finish_reason,
            done=True,
        )

def _chat_request(adapter: OpenAICompatibleAdapter, request: ModelRequest) -> tuple[dict, dict[str, str]]:
    config = adapter.config
    effort = reasoning_effort(config, request)
    tools, names, aliases = alias_tools(request.tools)
    options = {
        "model": config.model,
        "messages": _provider_messages(request.messages, names),
        "tools": (tools or None) if capability(adapter, "supports_tools", True) else None,
        "response_format": request.response_format if capability(adapter, "supports_json_object", True) or capability(adapter, "supports_json_schema", False) else None,
        "temperature": request.temperature if request.temperature is not None else config.temperature,
        "max_tokens": request.max_tokens,
        "extra_body": request.extra_body,
    }
    if effort:
        options["reasoning_effort"] = effort
    return options, aliases


def _provider_messages(messages: list[dict], name_to_alias: dict[str, str]) -> list[dict]:
    """同步转换历史 assistant tool_calls，保持多轮工具协议一致。"""

    provider_messages = copy.deepcopy(messages)
    for message in provider_messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and isinstance(function.get("name"), str):
                name = function["name"]
                function["name"] = name_to_alias.get(name) or provider_tool_name(name)
    return provider_messages
