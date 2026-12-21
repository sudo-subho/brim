"""Request validation and non-streaming response contracts.

Strict subset enforcement (spec §8.2): unknown/unsupported fields are
rejected explicitly (Pydantic extra="forbid" -> HTTP 422), multimodal
content parts are rejected, and `seed` is never silently accepted.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_ROLES = ("system", "user", "assistant")


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def _text_only(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("multimodal content parts are not supported in M0")
        return value


class ChatRequest(BaseModel):
    """Supported M0 chat request subset. Everything else -> 422."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)

    @field_validator("messages")
    @classmethod
    def _roles(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        for message in messages:
            if message.role not in _ROLES:
                raise ValueError(f"unsupported role {message.role!r}")
        return messages


class ErrorBody(BaseModel):
    """OpenAI-style error object (sanitized)."""

    message: str
    type: str = "invalid_request_error"
    code: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


def error_json(message: str, type_: str, code: str | None = None) -> dict:
    return {"error": {"message": message, "type": type_, "code": code}}
