# TinyFactory

English | [中文](./README.zh-CN.md)

TinyFactory is a tiny, readable Hugging Face Transformers toolkit for local
pretraining, supervised fine-tuning, inference, chat, generic pipeline tasks,
and serving.

## Setup

```bash
uv sync
```

## Layout

YAML examples are grouped by workflow under `examples/`. Local toy datasets and
media files live under `data/`.

## Pretraining

Use `stage: pt` for causal language modeling. Text PT concatenates tokenized
text and chunks it with `train.block_size`, so tokens are packed instead of
wasted per row.

```bash
uv run tiny train examples/train/pt.yaml
```

`model.from_scratch: false` loads existing weights for continued pretraining.
`model.from_scratch: true` loads only the model config and tokenizer, then
randomly initializes weights.

Vision-language PT is also available. It uses sample-level full-token loss;
text-only PT is the path that uses packing/group_texts.

```bash
uv run tiny train examples/train/pt_vl.yaml
```

## SFT Training

Use `tiny train` for supervised fine-tuning. LoRA SFT is the default lightweight
path; full-parameter SFT is available by setting `train.lora: false`.

```bash
uv run tiny train examples/train/lora_sft.yaml
uv run tiny train examples/train/full_sft.yaml
```

Image-text SFT uses `model.model_type: vision` and Hugging Face
`AutoModelForImageTextToText`:

```bash
uv run tiny train examples/train/lora_sft_vl.yaml
uv run tiny train examples/train/full_sft_vl.yaml
```

Multi-GPU SFT uses PyTorch DDP. Each GPU loads one full model copy, and the
training data is split across processes:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29511 \
  -m tinyfactory.cli train examples/train/lora_sft.yaml
```

For DDP training, keep the training config as:

```yaml
model:
  device_map: null
```

Supported JSON/JSONL records:

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
{"text":"already formatted training text"}
{"prompt":"...","response":"..."}
{"instruction":"...","input":"...","output":"..."}
```

Vision-language JSON records:

```json
{"messages":[{"role":"user","content":"<image>Describe it"},{"role":"assistant","content":"..."}],"images":["mllm_demo_data/1.jpg"]}
```

The saved LoRA adapter can be used for inference by setting:

```yaml
model:
  adapter_path: outputs/lora_sft
```

Full SFT saves full model weights in its `output_dir`, so no LoRA merge step is
needed.

## Chat-Style Generation

Use this path for text chat and vision-language chat. It uses
`AutoModelForCausalLM` or `AutoModelForImageTextToText` directly so CLI chat and
the OpenAI-compatible API can stream tokens.

```bash
uv run tiny infer examples/infer/text.yaml --prompt "Introduce TinyFactory"
uv run tiny chat examples/infer/text.yaml
uv run tiny infer examples/infer/vision.yaml --image /path/to/image.jpg --prompt "Describe this image."
uv run tiny chat examples/infer/vision.yaml
```

## Generic HF Pipeline Tasks

Use this path for any task supported by `transformers.pipeline`, such as text
classification, ASR, TTS, image-to-text, translation, summarization, and more.
Set `model.task` in YAML; no TinyFactory code change is needed for new pipeline
tasks.

```bash
uv run tiny run examples/run/text_classification.yaml
uv run tiny run examples/run/asr.yaml --file /path/to/audio.wav
uv run tiny run examples/run/tts.yaml
```

## Serving

If `model.task` is null, `tiny serve` starts an OpenAI-compatible chat API:

```bash
uv run tiny serve examples/serve/serve.yaml
```

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

OpenAI-style image content works when `model.model_type: vision`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }]
  }'
```

If `model.task` is set, `tiny serve` starts a generic pipeline API:

```bash
uv run tiny serve examples/run/text_classification.yaml
```

```bash
curl http://localhost:8000/v1/pipeline \
  -H 'Content-Type: application/json' \
  -d '{"input":"TinyFactory is clean.","extra":{"top_k":1}}'
```

## Config Notes

YAML `extra` fields are plain key/value maps, not Python function calls and not
comma-separated lists.

```yaml
infer:
  extra:
    top_k: 20
    min_p: 0.05
```

TinyFactory intentionally uses Hugging Face Transformers only. vLLM support was
removed to keep this codebase small and easy to reason about.
