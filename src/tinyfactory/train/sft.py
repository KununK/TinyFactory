from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from tinyfactory.config import ModelConfig, TrainConfig
from tinyfactory.train.modeling import load_causal_lm, load_image_text_model


def run_sft(model_config: ModelConfig, train_config: TrainConfig) -> None:
    if model_config.model_type == "vision":
        return _run_vision_sft(model_config, train_config)
    return _run_text_sft(model_config, train_config)


def _run_text_sft(model_config: ModelConfig, train_config: TrainConfig) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_causal_lm(model_config)
    if train_config.gradient_checkpointing:
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if model_config.adapter_path:
        model = PeftModel.from_pretrained(model, model_config.adapter_path, is_trainable=True)
    elif train_config.lora:
        model = get_peft_model(model, _lora_config(train_config))

    train_data = _prepare_dataset(_load_data(train_config.data, train_config.split), tokenizer, train_config)
    eval_data = None
    if train_config.eval_data:
        eval_data = _prepare_dataset(
            _load_data(train_config.eval_data, train_config.eval_split),
            tokenizer,
            train_config,
        )

    trainer = Trainer(
        model=model,
        args=_training_args(train_config, eval_data is not None),
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8,
        ),
    )
    trainer.train()
    trainer.save_model(train_config.output_dir)
    tokenizer.save_pretrained(train_config.output_dir)


def _run_vision_sft(model_config: ModelConfig, train_config: TrainConfig) -> None:
    processor = AutoProcessor.from_pretrained(
        model_config.name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_image_text_model(model_config)
    if train_config.gradient_checkpointing:
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if model_config.adapter_path:
        model = PeftModel.from_pretrained(model, model_config.adapter_path, is_trainable=True)
    elif train_config.lora:
        model = get_peft_model(model, _lora_config(train_config))

    train_data = _limit_dataset(_load_data(train_config.data, train_config.split), train_config)
    eval_data = None
    if train_config.eval_data:
        eval_data = _limit_dataset(_load_data(train_config.eval_data, train_config.eval_split), train_config)

    trainer = Trainer(
        model=model,
        args=_training_args(train_config, eval_data is not None),
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=processor,
        data_collator=lambda batch: _vision_collate(batch, processor, train_config),
    )
    trainer.train()
    trainer.save_model(train_config.output_dir)
    processor.save_pretrained(train_config.output_dir)


def _load_data(path_or_name: str, split: str) -> Dataset:
    path = Path(path_or_name)
    if not path.exists():
        return load_dataset(path_or_name, split=split)
    if path.suffix in {".json", ".jsonl"}:
        return load_dataset("json", data_files=str(path), split="train")
    if path.suffix == ".csv":
        return load_dataset("csv", data_files=str(path), split="train")
    if path.suffix in {".txt", ".text"}:
        return load_dataset("text", data_files=str(path), split="train")
    raise ValueError(f"unsupported data file: {path}")


def _prepare_dataset(data: Dataset, tokenizer: Any, config: TrainConfig) -> Dataset:
    return _limit_dataset(data, config).map(
        lambda example: _encode_example(example, tokenizer, config),
        remove_columns=data.column_names,
    )


def _encode_example(example: dict[str, Any], tokenizer: Any, config: TrainConfig) -> dict[str, list[int]]:
    messages = _messages_from_example(example, config)
    if messages is not None:
        return _tokenize_messages(messages, tokenizer, config)

    text = example.get(config.text_field)
    if text:
        return _tokenize_text(_with_eos(str(text), tokenizer, config), tokenizer, config)

    raise ValueError(f"cannot format example with keys: {list(example)}")


def _messages_from_example(example: dict[str, Any], config: TrainConfig) -> list[dict[str, str]] | None:
    messages = _maybe_json(example.get(config.messages_field))
    if isinstance(messages, list):
        return [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in messages]

    prompt = example.get(config.prompt_field)
    response = example.get(config.response_field)
    if prompt is None:
        prompt = _join(example.get(config.instruction_field), example.get(config.input_field))
    if response is None:
        response = example.get(config.output_field)
    if prompt is None or response is None:
        return None

    return [
        {"role": "user", "content": str(prompt)},
        {"role": "assistant", "content": str(response)},
    ]


def _tokenize_text(text: str, tokenizer: Any, config: TrainConfig) -> dict[str, list[int]]:
    encoded = tokenizer(text, max_length=config.max_seq_length, truncation=True)
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded


def _tokenize_messages(messages: list[dict[str, Any]], tokenizer: Any, config: TrainConfig) -> dict[str, list[int]]:
    text = _with_eos(_render_messages(messages, tokenizer), tokenizer, config)
    encoded = tokenizer(text, max_length=config.max_seq_length, truncation=True)
    input_ids = encoded["input_ids"]
    if not config.assistant_only_loss:
        encoded["labels"] = input_ids.copy()
        return encoded

    labels = [-100] * len(input_ids)
    mask = _assistant_mask(messages, tokenizer, config, len(input_ids))
    for i, keep in enumerate(mask):
        if keep:
            labels[i] = input_ids[i]
    encoded["labels"] = labels
    return encoded


def _vision_collate(examples: list[dict[str, Any]], processor: Any, config: TrainConfig) -> dict[str, Any]:
    texts: list[str] = []
    images: list[Image.Image] = []
    masks: list[list[int]] = []
    for example in examples:
        messages, example_images = _format_vision_example(example, config)
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
        images.extend(example_images)
        masks.append(_assistant_mask(messages, processor, config))

    batch = processor(
        text=texts,
        images=images or None,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=config.max_seq_length,
    )
    labels = batch["input_ids"].clone()
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100
    if config.assistant_only_loss:
        labels[:] = -100
        for row, mask in enumerate(masks):
            for col, keep in enumerate(mask[: labels.shape[1]]):
                if keep:
                    labels[row, col] = batch["input_ids"][row, col]
    batch["labels"] = labels
    return batch


def _format_vision_example(example: dict[str, Any], config: TrainConfig) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    messages = _maybe_json(example.get(config.messages_field))
    if not isinstance(messages, list):
        messages = _messages_from_example(example, config)
    if not isinstance(messages, list):
        text = example.get(config.text_field)
        if text:
            return [{"role": "assistant", "content": [{"type": "text", "text": str(text)}]}], []
        raise ValueError(f"cannot format vision example with keys: {list(example)}")

    image_paths = _as_list(_maybe_json(example.get(config.images_field)))
    image_i = 0
    result: list[dict[str, Any]] = []
    images: list[Image.Image] = []

    for message in messages:
        blocks: list[dict[str, Any]] = []
        parts = str(message.get("content", "")).split("<image>")
        for i, part in enumerate(parts):
            if part:
                blocks.append({"type": "text", "text": part})
            if i < len(parts) - 1 and image_i < len(image_paths):
                path = _image_path(image_paths[image_i], config)
                blocks.append({"type": "image", "image": str(path)})
                images.append(Image.open(path).convert("RGB"))
                image_i += 1
        result.append({"role": message.get("role", "user"), "content": blocks or [{"type": "text", "text": ""}]})

    if image_i < len(image_paths):
        target = next((m for m in result if m["role"] == "user"), result[0])
        extra_blocks = []
        for path in image_paths[image_i:]:
            path = _image_path(path, config)
            extra_blocks.append({"type": "image", "image": str(path)})
            images.append(Image.open(path).convert("RGB"))
        target["content"] = extra_blocks + target["content"]
    return result, images


def _training_args(config: TrainConfig, do_eval: bool) -> TrainingArguments:
    return TrainingArguments(
        output_dir=config.output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        max_steps=config.max_steps,
        warmup_ratio=config.warmup_ratio,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        bf16=config.bf16,
        fp16=config.fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        optim=config.optim,
        lr_scheduler_type=config.lr_scheduler_type,
        report_to=config.report_to,
        eval_strategy="steps" if do_eval else "no",
        remove_unused_columns=False,
        **config.extra,
    )


def _limit_dataset(data: Dataset, config: TrainConfig) -> Dataset:
    if config.max_samples:
        return data.select(range(min(config.max_samples, len(data))))
    return data


def _lora_config(config: TrainConfig) -> LoraConfig:
    return LoraConfig(
        task_type="CAUSAL_LM",
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
    )


def _with_eos(text: str, tokenizer: Any, config: TrainConfig) -> str:
    eos = _tokenizer(tokenizer).eos_token
    if config.add_eos_token and eos and not text.endswith(eos):
        return text + eos
    return text


def _assistant_mask(
    messages: list[dict[str, Any]],
    tokenizer_or_processor: Any,
    config: TrainConfig,
    length: int | None = None,
) -> list[int]:
    mask = _hf_assistant_mask(messages, tokenizer_or_processor, config, length)
    if mask is not None:
        return mask

    tokenizer = _tokenizer(tokenizer_or_processor)
    text = _with_eos(_render_messages(messages, tokenizer_or_processor), tokenizer, config)
    length = length or len(tokenizer(text, max_length=config.max_seq_length, truncation=True)["input_ids"])
    mask = [0] * length
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        start_text = _render_messages(messages[:index], tokenizer_or_processor, add_generation_prompt=True)
        end_text = _render_messages(messages[: index + 1], tokenizer_or_processor)
        start = len(tokenizer(start_text)["input_ids"])
        end = len(tokenizer(end_text)["input_ids"])
        if index == len(messages) - 1:
            end = length
        for pos in range(start, min(end, length)):
            mask[pos] = 1
    return mask


def _hf_assistant_mask(
    messages: list[dict[str, Any]],
    tokenizer_or_processor: Any,
    config: TrainConfig,
    length: int | None,
) -> list[int] | None:
    chat_template = getattr(tokenizer_or_processor, "chat_template", None) or getattr(
        _tokenizer(tokenizer_or_processor), "chat_template", None
    )
    if "{% generation" not in str(chat_template):
        return None
    try:
        output = tokenizer_or_processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
    except Exception:
        return None

    if not hasattr(output, "get"):
        return None
    mask = output.get("assistant_masks") or output.get("assistant_tokens_mask")
    if mask is None:
        return None
    if isinstance(mask, list) and mask and isinstance(mask[0], list):
        mask = mask[0]
    if length is None:
        length = min(len(mask), config.max_seq_length)
    mask = list(mask[:length])
    if any(message.get("role") == "assistant" for message in messages) and not any(mask):
        return None
    if len(mask) < length:
        fill = 1 if messages and messages[-1].get("role") == "assistant" else 0
        mask.extend([fill] * (length - len(mask)))
    return mask


def _render_messages(messages: list[dict[str, Any]], tokenizer: Any, add_generation_prompt: bool = False) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    except Exception:
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)


def _tokenizer(tokenizer_or_processor: Any) -> Any:
    return getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)


def _join(*parts: Any) -> str | None:
    values = [str(part) for part in parts if part]
    return "\n".join(values) if values else None


def _maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _image_path(path: str, config: TrainConfig) -> Path:
    image_path = Path(path)
    if image_path.is_absolute():
        return image_path
    root = Path(config.image_root) if config.image_root else Path(config.data).parent
    return root / image_path


class _PlainTokenizer:
    eos_token = ""

    def apply_chat_template(self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = False) -> str:
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
