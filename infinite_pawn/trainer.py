"""Launch and monitor MiniMax H3 joint video+audio (t2va) LoRA training on DGX Spark via musubi-tuner."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shlex
import subprocess

from .config import Settings
from .dataset import _write_musubi_files
from .spark_mode import SparkModeClient


log = logging.getLogger(__name__)


def sync_and_train_lora(
    settings: Settings,
    local_dataset_dir: Path,
    *,
    lora_id: str = "pawn_stars_v1",
    name: str = "Pawn Stars Broadcast",
    trigger: str = "pawnstars_tv",
    kind: str = "look",
    steps: int = 400,
    rank: int = 16,
    lr: float = 1e-4,
    size: str = "small",
    save_every: int = 100,
    resume: bool = False,
) -> Path:
    """Sync prepared dataset to Spark Studio and run musubi-tuner t2va LoRA training."""
    manifest_path = local_dataset_dir / "dataset.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    studio_home = "/var/lib/imagination-studio/projects"
    remote_dataset_dir = f"{studio_home}/train/{lora_id}"

    # Rewrite dataset.toml and videos.jsonl with the target paths on Spark before syncing
    staged_dir = local_dataset_dir / ".spark_stage"
    staged_dir.mkdir(parents=True, exist_ok=True)
    _write_musubi_files(staged_dir, manifest, remote_root=remote_dataset_dir)

    ssh = settings.spark_ssh.strip()
    if ssh:
        log.info("Syncing dataset (%d clips) to %s:%s", len(manifest["items"]), ssh, remote_dataset_dir)
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", ssh, f"mkdir -p {shlex.quote(remote_dataset_dir + '/media')}"],
            check=True,
        )
        subprocess.run(
            [
                "rsync",
                "-az",
                "--info=progress2",
                f"{local_dataset_dir / 'media'}/",
                f"{ssh}:{remote_dataset_dir}/media/",
            ],
            check=True,
        )
        for fname in ("dataset.json", "metadata.jsonl", "videos.jsonl", "dataset.toml"):
            subprocess.run(
                ["scp", "-q", "-o", "BatchMode=yes", str(staged_dir / fname), f"{ssh}:{remote_dataset_dir}/{fname}"],
                check=True,
            )
    else:
        target = Path(remote_dataset_dir)
        (target / "media").mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", f"{local_dataset_dir / 'media'}/", f"{target / 'media'}/"], check=True)
        for fname in ("dataset.json", "metadata.jsonl", "videos.jsonl", "dataset.toml"):
            (target / fname).write_text((staged_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    if settings.spark_mode_url and settings.spark_auto_switch:
        log.info("Switching Spark to idle mode before musubi-tuner LoRA training for full GPU memory headroom")
        SparkModeClient(settings.spark_mode_url).switch_to("idle")

    resume_flag = "--resume" if resume else ""
    train_cmd = (
        "set -euo pipefail\n"
        f"set -a; source {shlex.quote(settings.spark_studio_env)}; set +a\n"
        f"cd {shlex.quote(settings.spark_studio_app)}\n"
        "bash spark/comfy.sh stop >/dev/null 2>&1 || true\n"
        "mkdir -p \"$HOME/infinite-pawn-tools/triton_cache\"\n"
        "export TRITON_CACHE_DIR=\"$HOME/infinite-pawn-tools/triton_cache\"\n"
        f"{shlex.quote(settings.spark_studio_python)} spark/train_lora.py "
        f"--home {shlex.quote(studio_home)} "
        f"--dataset {shlex.quote(remote_dataset_dir)} "
        f"--lora {shlex.quote(lora_id)} "
        f"--name {shlex.quote(name)} "
        f"--trigger {shlex.quote(trigger)} "
        f"--kind {shlex.quote(kind)} "
        f"--steps {int(steps)} "
        f"--rank {int(rank)} "
        f"--lr {lr} "
        f"--size {shlex.quote(size)} "
        f"--save-every {int(save_every)} "
        f"{resume_flag}\n"
    )

    log.info("Starting musubi-tuner MiniMax H3 t2va LoRA training on Spark (%s, %d steps, size=%s)", lora_id, steps, size)
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", ssh, "bash", "-s"] if ssh else ["bash", "-s"]
    proc = subprocess.run(cmd, input=train_cmd, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Spark LoRA training failed with exit code {proc.returncode}")

    return Path(f"{studio_home}/loras/{lora_id}.safetensors")
