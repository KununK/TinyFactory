from __future__ import annotations

from itertools import chain
from typing import Any

from peft import PeftModel, get_peft_model
from transformers import AutoProcessor, AutoTokenizer, DataCollatorForLanguageModeling, Trainer

from tinyfactory.config import ModelConfig, TrainConfig
from tinyfactory.train.modeling import load_causal_lm, load_image_text_model
from tinyfactory.train.sft import (
    _format_vision_example,
    _limit_dataset,
    _load_data,
    _lora_config,
    _training_args,
    _with_eos,
)


def run_pt(model_config: ModelConfig, train_config: TrainConfig) -> None:
    if model_config.model_type == "vision":
        return _run_vision_pt(model_config, train_config)
    return _run_text_pt(model_config, train_config)


def _run_text_pt(model_config: ModelConfig, train_config: TrainConfig) -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _prepare_model(load_causal_lm(model_config), model_config, train_config)
    train_data = _prepare_text_dataset(_load_data(train_config.data, train_config.split), tokenizer, train_config)
    if len(train_data) == 0:
        raise ValueError("no PT blocks were created; lower train.block_size or add more text")
    eval_data = None
    if train_config.eval_data:
        eval_data = _prepare_text_dataset(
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
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(train_config.output_dir)
    tokenizer.save_pretrained(train_config.output_dir)


def _run_vision_pt(model_config: ModelConfig, train_config: TrainConfig) -> None:
    processor = AutoProcessor.from_pretrained(
        model_config.name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = _prepare_model(load_image_text_model(model_config), model_config, train_config)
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


def _prepare_text_dataset(data: Any, tokenizer: Any, config: TrainConfig) -> Any:
    data = _limit_dataset(data, config)
    text_field = config.text_field if config.text_field in data.column_names else data.column_names[0]

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        texts = [_with_eos(str(text), tokenizer, config) for text in batch[text_field] if text]
        return tokenizer(texts)

    tokenized = data.map(tokenize, batched=True, remove_columns=data.column_names)
    return tokenized.map(lambda batch: _group_texts(batch, config), batched=True)


def _group_texts(batch: dict[str, list[list[int]]], config: TrainConfig) -> dict[str, list[list[int]]]:
    block_size = config.block_size or config.max_seq_length
    input_ids = list(chain.from_iterable(batch["input_ids"]))
    total_length = len(input_ids) // block_size * block_size
    input_ids = [input_ids[i : i + block_size] for i in range(0, total_length, block_size)]
    return {"input_ids": input_ids, "attention_mask": [[1] * len(ids) for ids in input_ids]}


def _vision_collate(examples: list[dict[str, Any]], processor: Any, config: TrainConfig) -> dict[str, Any]:
    texts: list[str] = []
    images = []
    for example in examples:
        messages, example_images = _format_vision_example(example, config)
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
        images.extend(example_images)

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
    batch["labels"] = labels
    return batch


def _prepare_model(model: Any, model_config: ModelConfig, train_config: TrainConfig) -> Any:
    if train_config.gradient_checkpointing:
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if model_config.adapter_path:
        return PeftModel.from_pretrained(model, model_config.adapter_path, is_trainable=True)
    if train_config.lora:
        return get_peft_model(model, _lora_config(train_config))
    return model
