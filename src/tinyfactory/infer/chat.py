from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import torch
from PIL import Image
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    TextIteratorStreamer,
)

from tinyfactory.config import InferConfig, ModelConfig


@dataclass
class GenerateResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class HFChatEngine:
    def __init__(self, model_config: ModelConfig, infer_config: InferConfig):
        self.model_config = model_config
        self.infer_config = infer_config
        if model_config.model_type == "vision":
            self.processor = AutoProcessor.from_pretrained(
                model_config.name_or_path,
                trust_remote_code=model_config.trust_remote_code,
            )
            self.tokenizer = self.processor.tokenizer
            model_cls = AutoModelForImageTextToText
        else:
            self.processor = None
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_config.name_or_path,
                trust_remote_code=model_config.trust_remote_code,
            )
            model_cls = AutoModelForCausalLM

        self.model = model_cls.from_pretrained(model_config.name_or_path, **self._model_kwargs(model_config))
        if model_config.adapter_path:
            self.model = PeftModel.from_pretrained(self.model, model_config.adapter_path)
        self.model.eval()

    def generate(
        self, prompt: str, images: list[str] | None = None, **overrides: object
    ) -> GenerateResult:
        return self.generate_messages([{"role": "user", "content": prompt}], images=images, **overrides)

    def generate_messages(
        self, messages: list[dict[str, object]], **overrides: object
    ) -> GenerateResult:
        inputs = self._inputs(messages, overrides.pop("images", None))
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        prompt_tokens = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **self._generate_kwargs(overrides))

        new_ids = output_ids[0, prompt_tokens:]
        output = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return GenerateResult(output, prompt_tokens, int(new_ids.numel()))

    def stream_messages(self, messages: list[dict[str, object]], **overrides: object) -> Iterator[str]:
        inputs = self._inputs(messages, overrides.pop("images", None))
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        kwargs = {**inputs, **self._generate_kwargs(overrides), "streamer": streamer}
        errors: list[BaseException] = []
        thread = Thread(target=self._generate_in_thread, args=(kwargs, streamer, errors), daemon=True)
        thread.start()
        for chunk in streamer:
            yield chunk
        thread.join()
        if errors:
            raise RuntimeError("generation failed") from errors[0]

    @property
    def model_name(self) -> str:
        return self.model_config.name_or_path

    @property
    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _render(self, messages: list[dict[str, object]]) -> str:
        if self.infer_config.system_prompt:
            messages = [{"role": "system", "content": self.infer_config.system_prompt}] + messages
        try:
            return self.tokenizer.apply_chat_template(
                [_text_message(message) for message in messages],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            return "\n".join(f"{m['role']}: {_message_text(m)}" for m in messages) + "\nassistant:"

    def _inputs(self, messages: list[dict[str, object]], images: object = None) -> dict[str, torch.Tensor]:
        if self.model_config.model_type == "text":
            return self.tokenizer(self._render(messages), return_tensors="pt")

        vision_messages, loaded_images = _vision_messages(messages, _as_list(images) or self.infer_config.images)
        if self.infer_config.system_prompt:
            vision_messages = [{"role": "system", "content": self.infer_config.system_prompt}] + vision_messages
        text = self.processor.apply_chat_template(
            vision_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.processor(text=[text], images=loaded_images or None, return_tensors="pt")

    def _generate_kwargs(self, overrides: dict[str, object]) -> dict[str, object]:
        kwargs = {
            "max_new_tokens": self.infer_config.max_new_tokens,
            "temperature": self.infer_config.temperature,
            "top_p": self.infer_config.top_p,
            "repetition_penalty": self.infer_config.repetition_penalty,
        }
        kwargs.update(self.infer_config.extra)
        kwargs.update({key: value for key, value in overrides.items() if value is not None})
        if "max_tokens" in kwargs:
            kwargs["max_new_tokens"] = kwargs.pop("max_tokens")

        if self.tokenizer.eos_token_id is not None:
            kwargs.setdefault("pad_token_id", self.tokenizer.eos_token_id)
        if float(kwargs.get("temperature", 0)) > 0:
            kwargs.setdefault("do_sample", True)
        else:
            kwargs.setdefault("do_sample", False)
        if kwargs.get("do_sample") is False:
            kwargs.pop("temperature", None)
            kwargs.pop("top_p", None)
        if float(kwargs.get("repetition_penalty", 1.0)) == 1.0:
            kwargs.pop("repetition_penalty", None)
        return kwargs

    def _generate_in_thread(
        self,
        kwargs: dict[str, object],
        streamer: TextIteratorStreamer,
        errors: list[BaseException],
    ) -> None:
        try:
            with torch.inference_mode():
                self.model.generate(**kwargs)
        except BaseException as exc:
            errors.append(exc)
            streamer.on_finalized_text("", stream_end=True)

    @staticmethod
    def _model_kwargs(config: ModelConfig) -> dict[str, object]:
        kwargs: dict[str, object] = dict(config.extra)
        kwargs["trust_remote_code"] = config.trust_remote_code
        if config.dtype != "auto":
            kwargs["torch_dtype"] = _dtype(config.dtype)
        else:
            kwargs["torch_dtype"] = "auto"
        if config.device_map is not None:
            kwargs["device_map"] = config.device_map
        return kwargs


def _dtype(name: str) -> torch.dtype:
    table = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    try:
        return table[name.lower()]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype: {name}") from exc


def _as_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def _message_text(message: dict[str, object]) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        return "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(content)


def _text_message(message: dict[str, object]) -> dict[str, str]:
    return {"role": str(message.get("role", "user")), "content": _message_text(message)}


def _vision_messages(
    messages: list[dict[str, object]], images: list[str]
) -> tuple[list[dict[str, object]], list[Image.Image]]:
    last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=len(messages) - 1)
    result: list[dict[str, object]] = []
    loaded_images: list[Image.Image] = []

    for i, message in enumerate(messages):
        blocks = _content_blocks(message.get("content", ""))
        if i == last_user:
            blocks = [{"type": "image", "image": image} for image in images] + blocks
        for block in blocks:
            if block.get("type") == "image":
                loaded_images.append(_load_image(str(block["image"])))
        result.append({"role": message.get("role", "user"), "content": blocks})
    return result, loaded_images


def _content_blocks(content: object) -> list[dict[str, object]]:
    if isinstance(content, list):
        blocks = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                blocks.append({"type": "text", "text": item.get("text", "")})
            elif item.get("type") == "image_url":
                image_url = item.get("image_url", "")
                blocks.append({"type": "image", "image": image_url.get("url", image_url)})
            elif item.get("type") == "image":
                blocks.append({"type": "image", "image": item.get("image") or item.get("url")})
        return blocks
    return [{"type": "text", "text": str(content)}]


def _load_image(source: str) -> Image.Image:
    if source.startswith("data:image"):
        data = base64.b64decode(source.split(",", 1)[1])
        return Image.open(io.BytesIO(data)).convert("RGB")
    if source.startswith(("http://", "https://")):
        with urlopen(source) as response:
            return Image.open(io.BytesIO(response.read())).convert("RGB")
    return Image.open(Path(source)).convert("RGB")
