# TinyFactory

TinyFactory is a tiny, readable Hugging Face Transformers toolkit for local
inference, chat, generic pipeline tasks, and serving.

## Setup

```bash
export UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
uv sync
```

## Chat-Style Generation

Use this path for text chat and vision-language chat. It uses
`AutoModelForCausalLM` or `AutoModelForImageTextToText` directly so CLI chat and
the OpenAI-compatible API can stream tokens.

```bash
uv run tiny infer examples/infer.yaml --prompt "Introduce TinyFactory"
uv run tiny chat examples/infer.yaml
uv run tiny infer examples/infer_vl.yaml --image /path/to/image.jpg --prompt "Describe this image."
```

## Generic HF Pipeline Tasks

Use this path for any task supported by `transformers.pipeline`, such as text
classification, ASR, TTS, image-to-text, translation, summarization, and more.
Set `model.task` in YAML; no TinyFactory code change is needed for new pipeline
tasks.

```bash
uv run tiny run examples/run_text_classification.yaml
uv run tiny run examples/run_asr.yaml --file /path/to/audio.wav
uv run tiny run examples/run_tts.yaml
```

## Serving

If `model.task` is null, `tiny serve` starts an OpenAI-compatible chat API:

```bash
uv run tiny serve examples/serve.yaml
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
uv run tiny serve examples/run_text_classification.yaml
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
