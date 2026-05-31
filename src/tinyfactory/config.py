from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ModelConfig(BaseModel):
    """Shared model loading options.

    Fields:
        name_or_path: Hugging Face model id or local model path.
        task: Optional transformers.pipeline task; keep null for chat/train.
        model_type: text = AutoModelForCausalLM, vision = AutoModelForImageTextToText.
        from_scratch: Training only; true initializes weights from config.
        adapter_path: Optional PEFT/LoRA adapter path.
        dtype: auto, bf16, bfloat16, fp16, float16, fp32, or float32.
        device_map: Transformers device_map; use null for torchrun/DDP training.
        trust_remote_code: Whether to allow custom code from the model repo.
        extra: Extra kwargs for from_pretrained/pipeline; with from_scratch, overrides config keys.
    """

    model_config = ConfigDict(extra="forbid")

    name_or_path: str
    task: str | None = None
    model_type: Literal["text", "vision"] = "text"
    from_scratch: bool = False
    adapter_path: str | None = None
    dtype: str = "auto"
    device_map: str | dict[str, Any] | None = "auto"
    trust_remote_code: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class InferConfig(BaseModel):
    """Chat-style generation options.

    Fields:
        images: Image paths, HTTP URLs, or data URLs for vision chat/infer.
        max_new_tokens: Maximum generated tokens.
        temperature: Sampling temperature; set 0 for greedy decoding.
        top_p: Nucleus sampling probability.
        repetition_penalty: Repetition penalty; 1.0 disables it.
        system_prompt: Optional system prompt prepended to each request.
        extra: Extra model.generate kwargs.
    """

    model_config = ConfigDict(extra="forbid")

    images: list[str] = Field(default_factory=list)
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    system_prompt: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ServeConfig(BaseModel):
    """HTTP server options.

    Fields:
        host: Server bind host.
        port: Server bind port.
    """

    model_config = ConfigDict(extra="forbid")

    host: str = "0.0.0.0"
    port: int = 8000


class RunConfig(BaseModel):
    """Generic transformers.pipeline task options.

    Fields:
        input: Pipeline input; can be text, number, list, dict, etc.
        files: File paths or URLs for file-based pipeline tasks.
        output: Optional output file path.
        device: Optional pipeline device, for example -1, 0, cpu, or cuda:0.
        extra: Extra pipeline-call kwargs.
    """

    model_config = ConfigDict(extra="forbid")

    input: Any | None = None
    files: list[str] = Field(default_factory=list)
    output: str | None = None
    device: int | str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class TrainConfig(BaseModel):
    """SFT and PT training options.

    Fields:
        stage: Training stage: sft or pt.
        data: Local json/jsonl/csv/txt file or Hugging Face dataset name.
        output_dir: Directory for checkpoints and final model/adapter/tokenizer/processor.
        split: Dataset split used when data is a Hugging Face dataset name.
        eval_data: Optional eval file or dataset name.
        eval_split: Eval split used when eval_data is a Hugging Face dataset name.
        image_root: Base directory for relative image paths.
        max_seq_length: Truncate tokenized examples to this length.
        block_size: PT text packing chunk length; null uses max_seq_length.
        max_samples: Optional cap on examples for smoke tests.
        per_device_train_batch_size: Batch size per GPU/CPU process.
        gradient_accumulation_steps: Accumulate steps before each optimizer update.
        learning_rate: AdamW learning rate.
        num_train_epochs: Number of epochs when max_steps is -1.
        max_steps: If positive, stop after this many optimizer steps.
        warmup_ratio: Fraction of training used for LR warmup.
        logging_steps: Log every N optimizer steps.
        save_steps: Save checkpoint every N optimizer steps.
        save_total_limit: Keep only the latest N checkpoints.
        bf16: Use bfloat16 training.
        fp16: Use float16 training.
        gradient_checkpointing: Save memory by recomputing activations.
        optim: Transformers optimizer name.
        lr_scheduler_type: Transformers LR scheduler name.
        report_to: Logging integrations, for example ["tensorboard"] or ["wandb"].
        lora: Train a LoRA adapter instead of full model weights.
        lora_r: LoRA rank.
        lora_alpha: LoRA alpha.
        lora_dropout: LoRA dropout.
        lora_target_modules: PEFT target modules, for example all-linear or a list of names.
        messages_field: Field name for chat-format examples.
        text_field: Field name for plain text or PT text examples.
        prompt_field: Field name for prompt-response examples.
        response_field: Field name for prompt-response answers.
        instruction_field: Field name for Alpaca-style instructions.
        input_field: Field name for optional Alpaca-style extra input.
        output_field: Field name for Alpaca-style answers.
        images_field: Field name containing image paths for vision SFT/PT.
        assistant_only_loss: SFT only; true trains assistant answer tokens.
        add_eos_token: Append tokenizer.eos_token when absent.
        extra: Extra TrainingArguments kwargs.
    """

    model_config = ConfigDict(extra="forbid")

    stage: Literal["sft", "pt"] = "sft"
    data: str
    output_dir: str = "outputs/sft"
    split: str = "train"
    eval_data: str | None = None
    eval_split: str = "validation"
    image_root: str | None = None
    max_seq_length: int = 2048
    block_size: int | None = None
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
    assistant_only_loss: bool = True
    add_eos_token: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class TinyConfig(BaseModel):
    """Top-level YAML config.

    Fields:
        model: Required model section.
        train: Required only for tiny train.
        infer: Used by tiny infer/chat and chat serving.
        run: Used by tiny run and pipeline serving.
        serve: Used by tiny serve.
    """

    model_config = ConfigDict(extra="forbid")

    model: ModelConfig
    train: TrainConfig | None = None
    infer: InferConfig = Field(default_factory=InferConfig)
    run: RunConfig = Field(default_factory=RunConfig)
    serve: ServeConfig = Field(default_factory=ServeConfig)


def load_config(path: str | Path) -> TinyConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return TinyConfig.model_validate(data)
