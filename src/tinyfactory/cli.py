from __future__ import annotations

import errno
import json
import socket
from typing import Any

import typer
from rich.console import Console

from tinyfactory.config import load_config

app = typer.Typer(help="TinyFactory: tiny LLM train, infer, and serve toolkit.")
console = Console()


@app.command()
def train(config: str) -> None:
    """Train or fine-tune a model from a YAML config."""
    from tinyfactory.train import run_sft

    cfg = load_config(config)
    if cfg.train is None:
        raise typer.BadParameter("config must contain a train section")
    if cfg.train.stage != "sft":
        raise typer.BadParameter(f"unsupported train stage: {cfg.train.stage}")
    run_sft(cfg.model, cfg.train)


@app.command()
def infer(
    config: str,
    prompt: str = typer.Option("", help="Prompt text."),
    image: list[str] | None = typer.Option(None, "--image", "-i", help="Image path or URL."),
) -> None:
    """Run local inference from a YAML config."""
    if not prompt:
        raise typer.BadParameter("please pass --prompt")
    from tinyfactory.infer import HFChatEngine

    cfg = load_config(config)
    engine = HFChatEngine(cfg.model, cfg.infer)
    console.print(engine.generate(prompt, images=image or cfg.infer.images).text)


@app.command()
def run(
    config: str,
    input: str | None = typer.Option(None, "--input", "-t", help="Text or JSON input."),
    file: list[str] | None = typer.Option(None, "--file", "-f", help="File path or URL."),
    output: str | None = typer.Option(None, "--output", "-o", help="Output file path."),
) -> None:
    """Run any Hugging Face pipeline task from a YAML config."""
    from tinyfactory.infer import HFPipelineEngine
    from tinyfactory.infer.pipeline import to_jsonable

    cfg = load_config(config)
    engine = HFPipelineEngine(cfg.model, cfg.run)
    result = engine.run(_maybe_json(input), file)
    output_path = output or cfg.run.output
    if output_path:
        engine.save(result, output_path)
        console.print(f"[green]saved[/green] {output_path}")
    else:
        console.print_json(json.dumps(to_jsonable(result), ensure_ascii=False))


@app.command()
def chat(
    config: str,
    image: list[str] | None = typer.Option(None, "--image", "-i", help="Image path or URL."),
) -> None:
    """Chat with a model from a YAML config."""
    from tinyfactory.infer import HFChatEngine

    cfg = load_config(config)
    engine = HFChatEngine(cfg.model, cfg.infer)
    messages: list[dict[str, str]] = []
    pending_images = list(image or cfg.infer.images)
    console.print("[dim]Type /exit to quit, /clear to reset history, /image PATH to attach an image.[/dim]")
    while True:
        try:
            text = console.input("[bold green]user> [/bold green]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text in {"/exit", "/quit"}:
            break
        if text == "/clear":
            messages.clear()
            console.print("[dim]history cleared[/dim]")
            continue
        if text.startswith("/image "):
            pending_images.append(text.split(" ", 1)[1])
            console.print("[dim]image attached to next message[/dim]")
            continue

        messages.append({"role": "user", "content": text})
        chunks: list[str] = []
        console.print("assistant> ", style="bold blue", end="")
        for chunk in engine.stream_messages(messages, images=pending_images):
            chunks.append(chunk)
            console.print(chunk, end="", markup=False, highlight=False)
            console.file.flush()
        console.print()
        pending_images.clear()
        messages.append({"role": "assistant", "content": "".join(chunks).strip()})


@app.command()
def serve(
    config: str,
    host: str | None = typer.Option(None, help="Override serve.host."),
    port: int | None = typer.Option(None, help="Override serve.port."),
) -> None:
    """Serve an OpenAI-compatible API from a YAML config."""
    import uvicorn

    from tinyfactory.infer import HFChatEngine, HFPipelineEngine
    from tinyfactory.serve import create_chat_app, create_pipeline_app

    cfg = load_config(config)
    bind_host = host or cfg.serve.host
    bind_port = port or cfg.serve.port
    bind_error = _bind_error(bind_host, bind_port)
    if bind_error and bind_error.errno == errno.EADDRINUSE:
        console.print(
            f"[red]{bind_host}:{bind_port} is already in use.[/red] "
            f"Try: tiny serve {config} --port {bind_port + 1}"
        )
        raise typer.Exit(1)
    if bind_error:
        console.print(f"[red]Cannot bind {bind_host}:{bind_port}:[/red] {bind_error}")
        raise typer.Exit(1)

    if cfg.model.task:
        app = create_pipeline_app(HFPipelineEngine(cfg.model, cfg.run))
    else:
        app = create_chat_app(HFChatEngine(cfg.model, cfg.infer))
    uvicorn.run(app, host=bind_host, port=bind_port)


def main() -> None:
    app()


def _bind_error(host: str, port: int) -> OSError | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, port))
            return None
    except OSError as exc:
        return exc


def _maybe_json(value: str | None) -> Any:
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


if __name__ == "__main__":
    main()
