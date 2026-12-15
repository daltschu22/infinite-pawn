"""Select the scriptwriter for a writing batch without changing the video or training backend."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import logging
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import tempfile
import time
from typing import Iterator

import requests

from .config import Settings
from .spark_mode import SparkModeClient
from .writer import OPENAI_EFFORT, OPENAI_MODEL, OPENAI_URL, WriterAPIError

log = logging.getLogger(__name__)
BASE = "Qwen3-14B-Q8_0.gguf"


def _command(settings: Settings, port: int) -> list[str]:
    adapter = settings.writer_lora
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", adapter):
        raise ValueError("Expected a writer adapter basename without a path")
    server = [
        "/opt/llama.cpp/build/bin/llama-server", "--offline", "--no-webui",
        "--host", "127.0.0.1", "--port", str(port), "--alias", adapter,
        "--model", BASE, "--lora", adapter + ".gguf", "--reasoning", "off",
        "--ctx-size", "16384", "--parallel", "1", "--n-gpu-layers", "all", "--cache-ram", "0",
    ]
    # A controlling terminal also closes the remote server if the worker exits.
    cmd = 'cd "$HOME/infinite-pawn-writer/gguf" && exec ' + shlex.join(server)
    if not settings.spark_ssh:
        return ["bash", "-c", cmd]
    return [
        "ssh", "-tt", "-o", "BatchMode=yes", "-o", "ControlMaster=no", "-S", "none",
        "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-L", f"127.0.0.1:{port}:127.0.0.1:{port}", settings.spark_ssh, cmd,
    ]


def _wait_ready(proc: subprocess.Popen, url: str, adapter: str) -> None:
    deadline = time.monotonic() + 150
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            response = requests.get(url + "/health", timeout=2)
            if response.ok:
                props = requests.get(url + "/props", timeout=5).json()
                models = requests.get(url + "/v1/models", timeout=5).json()["data"]
                loras = requests.get(url + "/lora-adapters", timeout=5).json()
                if (Path(props["model_path"]).name != BASE or props["model_ftype"] != "Q8_0"
                        or [m["id"] for m in models] != [adapter] or len(loras) != 1
                        or Path(loras[0]["path"]).name != adapter + ".gguf"
                        or loras[0]["id"] != 0 or loras[0]["scale"] != 1):
                    raise RuntimeError("Loaded writer model or LoRA does not match the requested adapter")
                log.info("Verified writer %s with %s at scale 1", BASE, adapter)
                return
        except (requests.ConnectionError, requests.Timeout):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Writer did not become ready (exit {proc.poll()})")


def openai_writer_settings(settings: Settings, model: str = OPENAI_MODEL) -> Settings:
    """Resolve secrets only for writing. Never pass the key to the general LLM endpoint."""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    key_file = os.environ.get("PAWN_OPENAI_KEY_FILE", "").strip()
    if not key and key_file:
        try:
            key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise WriterAPIError("Could not read PAWN_OPENAI_KEY_FILE") from None
    if not key or any(c.isspace() for c in key):
        raise WriterAPIError("Supply an OpenAI key via OPENAI_API_KEY or PAWN_OPENAI_KEY_FILE")
    return replace(settings, writer_provider="openai", llm_url=OPENAI_URL, llm_model=model,
                   llm_api_key=key, writer_lora="")


@contextmanager
def writer_settings(settings: Settings, mode: SparkModeClient) -> Iterator[Settings]:
    """Only local writers need a Spark mode switch."""
    if settings.writer_provider == "openai":
        cfg = openai_writer_settings(settings)
        log.info("Writing scripts with OpenAI %s (effort=%s)", cfg.llm_model, OPENAI_EFFORT)
        yield cfg
        return
    if settings.writer_provider != "local":
        raise ValueError("PAWN_WRITER_PROVIDER must be openai or local")
    if not settings.writer_lora:
        if mode.configured and settings.spark_auto_switch:
            log.info("Switching Spark to LLM mode (%s) for script batching", settings.spark_llm_mode)
            mode.switch_to(settings.spark_llm_mode)
        yield settings
        return

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = _command(settings, port)
    log.info("Switching Spark to LLM mode (managed writer %s)", settings.writer_lora)
    if mode.configured:
        if settings.spark_auto_switch:
            mode.switch_to("idle")
        elif not mode.is_ready("idle"):
            raise RuntimeError("The trained writer needs an idle GPU")
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile() as diagnostics:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=diagnostics, stderr=subprocess.STDOUT)
        try:
            try:
                _wait_ready(proc, url, settings.writer_lora)
            except Exception:
                diagnostics.seek(max(0, diagnostics.tell() - 1200))
                log.error("Writer startup failed: %s", diagnostics.read().decode(errors="replace"))
                raise
            yield replace(settings, llm_url=url + "/v1", llm_model=settings.writer_lora, llm_api_key="")
        finally:
            if proc.poll() is None:
                if settings.spark_ssh:
                    try:
                        proc.stdin.write(b"\x03")
                        proc.stdin.flush()
                    except BrokenPipeError:
                        pass
                else:
                    proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            proc.stdin.close()
