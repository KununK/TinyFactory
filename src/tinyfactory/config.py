from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name_or_path: str
    task: str | None = None
    model_type: Literal["text", "vision"] = "text"
    adapter_path: str | None = None
    dtype: str = "auto"
    device_map: str | dict[str, Any] | None = "auto"
    trust_remote_code: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class InferConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    images: list[str] = Field(default_factory=list)
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    system_prompt: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ServeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = 8000


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: Any | None = None
    files: list[str] = Field(default_factory=list)
    output: str | None = None
    device: int | str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class TinyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    infer: InferConfig = Field(default_factory=InferConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)


def load_config(path: str | Path) -> TinyConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return TinyConfig.model_validate(data)
