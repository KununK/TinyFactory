from __future__ import annotations

import json
import time
from collections.abc import Iterator
from typing import Any, Protocol
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from tinyfactory.infer.pipeline import to_jsonable


class ChatEngine(Protocol):
    model_name: str

    def generate_messages(self, messages: list[dict[str, object]], **kwargs: object) -> object:
        ...

    def stream_messages(self, messages: list[dict[str, object]], **kwargs: object) -> Iterator[str]:
        ...


class PipelineEngine(Protocol):
    model_name: str

    def run(self, value: Any = None, files: list[str] | None = None, **overrides: Any) -> Any:
        ...


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: str | list[dict[str, Any]]


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    repetition_penalty: float | None = None
    stream: bool = False


class PipelineRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    input: Any | None = None
    files: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


def create_chat_app(engine: ChatEngine) -> FastAPI:
    app = FastAPI(title="TinyFactory")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": engine.model_name, "object": "model"}],
        }

    @app.post("/v1/chat/completions", response_model=None)
    def chat(request: ChatCompletionRequest) -> Any:
        model = request.model or engine.model_name
        completion_id = f"chatcmpl-{uuid4().hex}"
        created = int(time.time())
        messages = [message.model_dump() for message in request.messages]
        overrides = _request_overrides(request)

        if request.stream:
            return StreamingResponse(
                _stream_chat(engine, messages, overrides, completion_id, created, model),
                media_type="text/event-stream",
            )

        result = engine.generate_messages(messages, **overrides)
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }

    return app


def create_pipeline_app(engine: PipelineEngine) -> FastAPI:
    app = FastAPI(title="TinyFactory")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, object]:
        return {
            "object": "list",
            "data": [{"id": engine.model_name, "object": "model"}],
        }

    @app.post("/v1/pipeline")
    def run(request: PipelineRequest) -> dict[str, object]:
        overrides = dict(request.model_extra or {})
        overrides.update(request.extra)
        result = engine.run(request.input, request.files, **overrides)
        return {
            "object": "pipeline.result",
            "model": engine.model_name,
            "result": to_jsonable(result),
        }

    return app


create_app = create_chat_app


def _request_overrides(request: ChatCompletionRequest) -> dict[str, Any]:
    overrides = dict(request.model_extra or {})
    extra = overrides.pop("extra", None)
    if isinstance(extra, dict):
        overrides.update(extra)
    if request.max_tokens is not None:
        overrides["max_new_tokens"] = request.max_tokens
    if request.temperature is not None:
        overrides["temperature"] = request.temperature
    if request.top_p is not None:
        overrides["top_p"] = request.top_p
    if request.repetition_penalty is not None:
        overrides["repetition_penalty"] = request.repetition_penalty
    return overrides


def _stream_chat(
    engine: ChatEngine,
    messages: list[dict[str, object]],
    overrides: dict[str, Any],
    completion_id: str,
    created: int,
    model: str,
) -> Iterator[str]:
    yield _sse(_stream_chunk(completion_id, created, model, role="assistant"))
    for text in engine.stream_messages(messages, **overrides):
        if text:
            yield _sse(_stream_chunk(completion_id, created, model, content=text))
    yield _sse(_stream_chunk(completion_id, created, model, finish_reason="stop"))
    yield "data: [DONE]\n\n"


def _stream_chunk(
    completion_id: str,
    created: int,
    model: str,
    content: str | None = None,
    role: str | None = None,
    finish_reason: str | None = None,
) -> dict[str, object]:
    delta = {}
    if role:
        delta["role"] = role
    if content:
        delta["content"] = content
    return {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def _sse(data: dict[str, object]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
