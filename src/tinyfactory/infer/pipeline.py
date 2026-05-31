from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import pipeline

from tinyfactory.config import ModelConfig, RunConfig


class HFPipelineEngine:
    def __init__(self, model_config: ModelConfig, run_config: RunConfig):
        self.model_config = model_config
        self.run_config = run_config
        self.pipe = pipeline(**self._pipeline_kwargs())

    @property
    def model_name(self) -> str:
        return self.model_config.name_or_path

    def run(self, value: Any = None, files: list[str] | None = None, **overrides: Any) -> Any:
        data = _pick_input(value, files or [], self.run_config)
        kwargs = {**self.run_config.extra, **{k: v for k, v in overrides.items() if v is not None}}
        return self.pipe(data, **kwargs)

    def save(self, result: Any, path: str) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(result, Image.Image):
            result.save(output)
        elif isinstance(result, list) and result and isinstance(result[0], Image.Image):
            result[0].save(output)
        elif isinstance(result, dict) and {"audio", "sampling_rate"} <= result.keys():
            _save_wav(output, result["audio"], int(result["sampling_rate"]))
        else:
            output.write_text(json.dumps(to_jsonable(result), ensure_ascii=False, indent=2))

    def _pipeline_kwargs(self) -> dict[str, Any]:
        kwargs = dict(self.model_config.extra)
        kwargs.update(
            model=self.model_config.name_or_path,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        if self.model_config.task:
            kwargs["task"] = self.model_config.task
        if self.model_config.dtype != "auto":
            kwargs["torch_dtype"] = _dtype(self.model_config.dtype)
        if self.run_config.device is not None:
            kwargs["device"] = self.run_config.device
        elif self.model_config.device_map is not None:
            kwargs["device_map"] = self.model_config.device_map
        return kwargs


def to_jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Image.Image):
        return {"image": f"{value.width}x{value.height}"}
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def _pick_input(value: Any, files: list[str], config: RunConfig) -> Any:
    if value is not None:
        return value
    if files:
        return files[0] if len(files) == 1 else files
    if config.input is not None:
        return config.input
    if config.files:
        return config.files[0] if len(config.files) == 1 else config.files
    raise ValueError("pipeline input is required")


def _save_wav(path: Path, audio: Any, sampling_rate: int) -> None:
    import numpy as np

    data = np.asarray(audio)
    if data.dtype.kind == "f":
        data = np.clip(data, -1, 1)
        data = (data * 32767).astype("int16")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1 if data.ndim == 1 else data.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(sampling_rate)
        wav.writeframes(data.tobytes())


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
