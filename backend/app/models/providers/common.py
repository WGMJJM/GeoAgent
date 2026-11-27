"""OpenAI SDK 连接生命周期与本地计数，供两种传输协议复用。"""

import ssl

from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from app.core.tokens import estimate_tokens
from app.models.adapter import ModelAdapter
from app.models.config import ModelConfig


class OpenAIAdapter(ModelAdapter):
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.count_tokens("")  # 启动时校验本地词表；配置错误不降级成另一种计数。
        self.timeout_seconds = config.timeout_seconds
        self.minimum_reasoning_effort = config.minimum_reasoning_effort
        self.completion_review_extra_body = config.completion_review_extra_body
        self.supports_stream = config.supports_stream
        self.supports_tools = config.supports_tools
        self.supports_json_object = config.supports_json_object
        self.supports_structured_output = config.supports_json_object
        self.supports_json_schema = config.supports_json_schema
        # 本地 Ollama、vLLM 等兼容服务通常不校验 API Key；官方或云端服务
        # 仍由用户在配置中填写真实密钥。OpenAI SDK 要求传入非空字符串，
        # 因此对无密钥的本地服务使用占位值，不会把它发送为业务凭据。
        base_url = config.base_url.strip() if config.base_url and config.base_url.strip() else None
        http_client = DefaultAsyncHttpxClient(verify=ssl.create_default_context()) if config.use_system_certificates else None
        self.client = AsyncOpenAI(api_key=config.api_key or "local", base_url=base_url, timeout=config.timeout_seconds, max_retries=0, http_client=http_client)

    def count_tokens(self, value: str) -> int:
        return estimate_tokens(value, self.config.tokenizer_file)

    async def close(self) -> None:
        await self.client.close()
