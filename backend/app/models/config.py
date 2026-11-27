"""模型配置。"""

from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, Field, model_validator

from app.core.models import ReasoningEffort
from app.core.tokens import DEFAULT_TOKENIZER_FILE


class ModelConfig(BaseModel):
    provider: str = "openai-compatible"
    wire_api: Literal["chat_completions", "responses"] = "chat_completions"
    base_url: str | None = None
    api_key: str | None = None
    use_system_certificates: bool = False
    model: str | None = None
    context_window_tokens: int | None = Field(default=None, ge=1)
    tokenizer_file: Path = DEFAULT_TOKENIZER_FILE
    timeout_seconds: int = Field(default=90, ge=1)
    temperature: float = Field(default=0.1, ge=0, le=2)
    supports_stream: bool = True
    supports_tools: bool = True
    supports_json_object: bool = True
    supports_json_schema: bool = False
    reasoning_efforts: list[ReasoningEffort] = Field(default_factory=list)
    default_reasoning_effort: ReasoningEffort | None = None
    completion_review_extra_body: dict | None = None

    @property
    def minimum_reasoning_effort(self) -> ReasoningEffort | None:
        return next((effort for effort in get_args(ReasoningEffort) if effort in self.reasoning_efforts), None)


class ModelProfile(ModelConfig):
    """启动时预加载的模型配置；API 返回时只暴露脱敏后的字段。"""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    model: str = Field(min_length=1)
    tokenizer_file: Path | None = None
    default: bool = False

    @model_validator(mode="after")
    def validate_reasoning_default(self):
        if self.default_reasoning_effort and self.default_reasoning_effort not in self.reasoning_efforts:
            raise ValueError("default_reasoning_effort 必须包含在 reasoning_efforts 中")
        return self

    def as_config(self, *, tokenizer_file: Path = DEFAULT_TOKENIZER_FILE) -> ModelConfig:
        values = self.model_dump(exclude={"id", "label", "default"})
        values["tokenizer_file"] = self.tokenizer_file or tokenizer_file
        return ModelConfig(**values)
