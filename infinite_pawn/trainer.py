"""Launch and monitor MiniMax H3 joint video+audio (t2va) LoRA training on DGX Spark via musubi-tuner."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
import logging
from pathlib import Path
import shlex
import subprocess

from .config import Settings
from .dataset import _write_musubi_files, video_partitions
from .media_checks import file_hash, picture_frames, streams
from .training_data import episode_key
from .spark_mode import SparkModeClient


log = logging.getLogger(__name__)


def plan_lora(dataset_dir: Path, *, size: str, frame_sample: int, steps: int | None,
              passes: int | None) -> tuple[dict, dict]:
    """CPU-only preflight. Return the exact training manifest and a cost/coverage report."""
    manifest = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    train, validation, pending = video_partitions(manifest)
    if frame_sample < 1 or (steps is not None and steps < 1) or (passes is not None and passes < 1):
        raise ValueError("Use positive steps, passes and frame sample")
    examples = len(train) * frame_sample
    budget = examples * passes if passes is not None else (steps or 400)
    hashes = set()
    for item in train + validation:
        path = Path(item["file"])
        if path.parent != Path("media") or path.suffix != ".mp4":
            raise ValueError(f"Unexpected clip path {path}")
        clip = dataset_dir / path
        video, _ = streams(clip)
        if video["avg_frame_rate"] != "24/1" or picture_frames(video) < 124:
            raise ValueError(f"{clip} needs at least 124 frames at 24 fps")
        digest = file_hash(clip)
        if digest in hashes:
            raise ValueError(f"Duplicate clip content at {clip}. Review before training.")
        hashes.add(digest)
        item["sha256"] = digest
    report = {
        "candidates": len(manifest["items"]), "pending_review": pending,
        "train_clips": len(train), "validation_clips": len(validation),
        "train_episodes": len({episode_key(i["source_episode"]) for i in train}),
        "validation_episodes": len({episode_key(i["source_episode"]) for i in validation}),
        "train_shot_types": dict(Counter(i.get("shot_type") for i in train)),
        "train_minutes": round(len(train) * 124 / 24 / 60, 2),
        "size": size, "steps": budget, "approx_passes": round(budget / examples, 2) if examples else None,
        "estimated_training_hours": round(budget * (113.3 if size == "standard" else 63) / 3600, 1),
    }
    return dict(manifest, items=train), report


def sync_and_train_lora(
    settings: Settings,
    local_dataset_dir: Path,
    *,
    lora_id: str = "pawn_stars_v1",
    name: str = "Pawn Stars Broadcast",
    trigger: str = "pawnstars_tv",
    kind: str = "look",
    steps: int | None = None,
    passes: int | None = None,
    rank: int = 16,
    lr: float = 1e-4,
    size: str = "small",
    save_every: int = 100,
    resume: bool = False,
    video_only: bool = True,
    frame_sample: int = 1,
) -> Path:
    """Sync prepared dataset to Spark Studio and run musubi-tuner MiniMax H3 LoRA training."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", lora_id):
        raise ValueError("Use a simple LoRA ID with letters, digits, dash or underscore")
    manifest, report = plan_lora(local_dataset_dir, size=size, steps=steps, passes=passes, frame_sample=frame_sample)
    log.info("Training plan: %s", report)
    if report["pending_review"] or not manifest["items"]:
        raise ValueError("Missing reviewed clips. Finish caption-dataset before training.")
    if trigger != manifest["trigger"]:
        raise ValueError("Training trigger must match the dataset")
    steps = report["steps"]
    studio_home = "/var/lib/imagination-studio/projects"
    remote_dataset_dir = f"{studio_home}/train/{lora_id}"

    # Studio reuses both cached latents and the latest checkpoint by directory.
    # Bind runs to the exact approved bytes, captions and training configuration.
    config = [manifest, size, rank, lr, video_only, frame_sample, kind, steps, save_every]
    fingerprint = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    staged_dir = local_dataset_dir / ".spark_stage"
    staged_dir.mkdir(parents=True, exist_ok=True)
    _write_musubi_files(staged_dir, manifest, remote_root=remote_dataset_dir)
    ssh = settings.spark_ssh.strip()
    shell = ["ssh", "-o", "BatchMode=yes", ssh, "bash", "-s"] if ssh else ["bash", "-s"]
    check_run = f"""
set -eu
folder={shlex.quote(remote_dataset_dir)}
marker="$folder/training.sha256"
if [ -e "{studio_home}/loras/{lora_id}.safetensors" ]; then
    echo "A finished LoRA already exists. Use a fresh name." >&2
    exit 1
fi
if [ "{int(resume)}" = 1 ]; then
    if [ ! -f "$marker" ] || [ "$(cat "$marker")" != "{fingerprint}" ]; then
        echo "Cannot resume with different or unknown training inputs. Use a fresh name." >&2
        exit 1
    fi
else
    mkdir -p "$(dirname "$folder")"
    mkdir "$folder" || {{ echo "Existing dataset. Use --resume or a fresh name." >&2; exit 1; }}
    echo "{fingerprint}" > "$marker"
fi
mkdir -p "$folder/media"
"""
    subprocess.run(shell, input=check_run, text=True, check=True)
    target = f"{ssh}:{remote_dataset_dir}" if ssh else remote_dataset_dir
    selected = "".join(item["file"] + "\n" for item in manifest["items"])
    subprocess.run(
        ["rsync", "-ac", "--files-from=-", f"{local_dataset_dir}/", f"{target}/"],
        input=selected, text=True, check=True,
    )
    metadata = [str(staged_dir / f) for f in ("dataset.json", "metadata.jsonl", "videos.jsonl", "dataset.toml")]
    subprocess.run(["rsync", "-a", *metadata, f"{target}/"], check=True)

    if settings.spark_mode_url and settings.spark_auto_switch:
        log.info("Switching Spark to idle mode before musubi-tuner LoRA training for full GPU memory headroom")
        SparkModeClient(settings.spark_mode_url).switch_to("idle")

    # Run Studio's train_lora.py with clean in-memory overrides for --video_only (prevents baked-in TV
    # background music/SFX from contaminating audio) and frame_sample (avoids 95%-identical overlapping windows).
    cli_args = [
        "--home", studio_home,
        "--dataset", remote_dataset_dir,
        "--lora", lora_id,
        "--name", name,
        "--trigger", trigger,
        "--kind", kind,
        "--steps", str(int(steps)),
        "--rank", str(int(rank)),
        "--lr", str(lr),
        "--size", size,
        "--save-every", str(int(save_every)),
    ]
    if resume:
        cli_args.append("--resume")

    wrapper_py = (
        "import re, sys\n"
        "sys.path.insert(0, 'spark')\n"
        "sys.path.insert(0, 'app')\n"
        "import train, train_lora\n"
        f"VIDEO_ONLY = {bool(video_only)!r}\n"
        f"FRAME_SAMPLE = {max(1, int(frame_sample))!r}\n"
        "_orig_toml = train.toml_text\n"
        "def _patched_toml(folder, kinds, size='standard'):\n"
        "    txt = _orig_toml(folder, kinds, size)\n"
        "    return re.sub(r'frame_sample\\s*=\\s*\\d+', f'frame_sample = {FRAME_SAMPLE}', txt)\n"
        "train.toml_text = _patched_toml\n"
        "_orig_plan = train_lora.plan\n"
        "def _patched_plan(args):\n"
        "    run = _orig_plan(args)\n"
        "    if VIDEO_ONLY and '--video_only' not in run['commands']['train']:\n"
        "        run['commands']['train'].append('--video_only')\n"
        "    return run\n"
        "train_lora.plan = _patched_plan\n"
        f"raise SystemExit(train_lora.main({cli_args!r}))\n"
    )

    train_cmd = (
        "set -euo pipefail\n"
        f"set -a; source {shlex.quote(settings.spark_studio_env)}; set +a\n"
        f"cd {shlex.quote(settings.spark_studio_app)}\n"
        "bash spark/comfy.sh stop >/dev/null 2>&1 || true\n"
        "mkdir -p \"$HOME/infinite-pawn-tools/triton_cache\"\n"
        "export TRITON_CACHE_DIR=\"$HOME/infinite-pawn-tools/triton_cache\"\n"
        f"{shlex.quote(settings.spark_studio_python)} -u - <<'__TRAIN_WRAPPER__'\n"
        f"{wrapper_py}"
        "__TRAIN_WRAPPER__\n"
    )

    log.info(
        "Starting musubi-tuner MiniMax H3 LoRA training on Spark (%s, %d steps, size=%s, video_only=%s, frame_sample=%d)",
        lora_id,
        steps,
        size,
        video_only,
        frame_sample,
    )
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", ssh, "bash", "-s"] if ssh else ["bash", "-s"]
    proc = subprocess.run(cmd, input=train_cmd, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Spark LoRA training failed with exit code {proc.returncode}")

    return Path(f"{studio_home}/loras/{lora_id}.safetensors")
