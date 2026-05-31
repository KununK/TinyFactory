from __future__ import annotations

from typing import Any

from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from tinyfactory.config import ModelConfig
from tinyfactory.utils import torch_dtype


def load_causal_lm(config: ModelConfig) -> Any:
    if not config.from_scratch:
        return AutoModelForCausalLM.from_pretrained(config.name_or_path, **model_kwargs(config))
    return _random_model(AutoModelForCausalLM, config)


def load_image_text_model(config: ModelConfig) -> Any:
    if not config.from_scratch:
        return AutoModelForImageTextToText.from_pretrained(config.name_or_path, **model_kwargs(config))
    return _random_model(AutoModelForImageTextToText, config)


def model_kwargs(config: ModelConfig) -> dict[str, Any]:
    kwargs = dict(config.extra)
    kwargs["trust_remote_code"] = config.trust_remote_code
    kwargs["torch_dtype"] = "auto" if config.dtype == "auto" else torch_dtype(config.dtype)
    if config.device_map is not None:
        kwargs["device_map"] = config.device_map
    return kwargs


def _random_model(auto_cls: Any, config: ModelConfig) -> Any:
    hf_config = AutoConfig.from_pretrained(config.name_or_path, trust_remote_code=config.trust_remote_code)
    for key, value in config.extra.items():
        setattr(hf_config, key, value)
    model = auto_cls.from_config(hf_config, trust_remote_code=config.trust_remote_code)
    if config.dtype != "auto":
        model.to(torch_dtype(config.dtype))
    return model
