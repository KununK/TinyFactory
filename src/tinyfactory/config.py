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


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Literal["sft"] = "sft"
    data: str
    output_dir: str = "outputs/sft"
    split: str = "train"
    eval_data: str | None = None
    eval_split: str = "validation"
    image_root: str | None = None
    max_seq_length: int = 2048
    max_samples: int | None = None
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-5
    num_train_epochs: float = 3.0
    max_steps: int = -1
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 2
    bf16: bool = False
    fp16: bool = False
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"
    report_to: list[str] = Field(default_factory=list)
    lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: str | list[str] = "all-linear"
    messages_field: str = "messages"
    text_field: str = "text"
    prompt_field: str = "prompt"
    response_field: str = "response"
    instruction_field: str = "instruction"
    input_field: str = "input"
    output_field: str = "output"
    images_field: str = "images"
    add_eos_token: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class TinyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    train: TrainConfig | None = None
    infer: InferConfig = Field(default_factory=InferConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)


def load_config(path: str | Path) -> TinyConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return TinyConfig.model_validate(data)
