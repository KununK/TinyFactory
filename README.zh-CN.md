# TinyFactory

[English](./README.md) | 中文

TinyFactory 是一个极简、清晰、易读的 Hugging Face Transformers 工具包，用于本地预训练、监督微调、推理、聊天、通用 pipeline 任务和服务部署。

## 环境安装

```bash
uv sync
```

## 目录结构

YAML 示例按工作流放在 `examples/` 下。本地玩具数据集和媒体文件放在 `data/` 下。

## 预训练

使用 `stage: pt` 做 causal language modeling。文本 PT 会把 tokenized text 拼接起来，再按 `train.block_size` 切块，因此 token 会被 packed，而不是按样本逐行浪费。

```bash
uv run tiny train examples/train/pt.yaml
```

`model.from_scratch: false` 会加载已有权重，用于 continued pretraining。
`model.from_scratch: true` 只加载模型 config 和 tokenizer，然后随机初始化权重。

也支持视觉语言 PT。当前视觉语言 PT 使用 sample-level full-token loss；只有文本 PT 使用 packing/group_texts。

```bash
uv run tiny train examples/train/pt_vl.yaml
```

## SFT 训练

使用 `tiny train` 做监督微调。LoRA SFT 是默认的轻量路径；设置 `train.lora: false` 可以做全参数 SFT。

```bash
uv run tiny train examples/train/lora_sft.yaml
uv run tiny train examples/train/full_sft.yaml
```

图文 SFT 使用 `model.model_type: vision` 和 Hugging Face `AutoModelForImageTextToText`：

```bash
uv run tiny train examples/train/lora_sft_vl.yaml
uv run tiny train examples/train/full_sft_vl.yaml
```

多卡 SFT 使用 PyTorch DDP。每张 GPU 加载一份完整模型，训练数据按进程切分：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29511 \
  -m tinyfactory.cli train examples/train/lora_sft.yaml
```

DDP 训练时，训练配置保持为：

```yaml
model:
  device_map: null
```

支持的 JSON/JSONL 记录格式：

```json
{"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
{"text":"already formatted training text"}
{"prompt":"...","response":"..."}
{"instruction":"...","input":"...","output":"..."}
```

视觉语言 JSON 记录格式：

```json
{"messages":[{"role":"user","content":"<image>Describe it"},{"role":"assistant","content":"..."}],"images":["mllm_demo_data/1.jpg"]}
```

保存后的 LoRA adapter 可以通过下面配置用于推理：

```yaml
model:
  adapter_path: outputs/lora_sft
```

Full SFT 会在 `output_dir` 保存完整模型权重，因此不需要额外合并 LoRA。

## Chat 风格生成

该路径用于文本聊天和视觉语言聊天。它直接使用 `AutoModelForCausalLM` 或 `AutoModelForImageTextToText`，因此 CLI chat 和 OpenAI-compatible API 都可以流式输出 token。

```bash
uv run tiny infer examples/infer/text.yaml --prompt "Introduce TinyFactory"
uv run tiny chat examples/infer/text.yaml
uv run tiny infer examples/infer/vision.yaml --image /path/to/image.jpg --prompt "Describe this image."
uv run tiny chat examples/infer/vision.yaml
```

## 通用 HF Pipeline 任务

该路径用于任何 `transformers.pipeline` 支持的任务，例如 text classification、ASR、TTS、image-to-text、translation、summarization 等。只需要在 YAML 里设置 `model.task`；新增 pipeline 任务不需要改 TinyFactory 代码。

```bash
uv run tiny run examples/run/text_classification.yaml
uv run tiny run examples/run/asr.yaml --file /path/to/audio.wav
uv run tiny run examples/run/tts.yaml
```

## 服务部署

如果 `model.task` 为 null，`tiny serve` 会启动 OpenAI-compatible chat API：

```bash
uv run tiny serve examples/serve/serve.yaml
```

```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hello"}],"stream":true}'
```

当 `model.model_type: vision` 时，支持 OpenAI-style image content：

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

如果 `model.task` 被设置，`tiny serve` 会启动通用 pipeline API：

```bash
uv run tiny serve examples/run/text_classification.yaml
```

```bash
curl http://localhost:8000/v1/pipeline \
  -H 'Content-Type: application/json' \
  -d '{"input":"TinyFactory is clean.","extra":{"top_k":1}}'
```

## 配置说明

YAML 里的 `extra` 字段是普通 key/value map，不是 Python 函数调用，也不是逗号分隔列表。

```yaml
infer:
  extra:
    top_k: 20
    min_p: 0.05
```

TinyFactory 有意只使用 Hugging Face Transformers。vLLM 支持已经移除，以保持代码库足够小、足够容易理解。
