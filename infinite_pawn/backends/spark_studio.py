"""DGX Spark Imagination Studio / TensorFold backend (Qwen-Image-2.1-Turbo + FastH3 / Ref2VA)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shlex
import subprocess
from typing import Any
import uuid

from ..config import Settings, nearest_valid_frames
from .base import MediaBackend


log = logging.getLogger(__name__)


class SparkStudioBackend(MediaBackend):
    """Drives Imagination Studio's TensorFold-accelerated Qwen-Image-2.1-Turbo + FastH3 on DGX Spark.

    Works either locally on the Spark (when `spark_ssh` is empty) or remotely over SSH + SCP.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.ssh_target = settings.spark_ssh.strip()
        self.app_dir = settings.spark_studio_app
        self.env_file = settings.spark_studio_env
        self.python_bin = settings.spark_studio_python
        self.remote_tmp = settings.spark_remote_tmp.rstrip("/")

    @property
    def is_remote(self) -> bool:
        return bool(self.ssh_target)

    def _run_shell(self, script: str, timeout: int = 1800) -> str:
        wrapped = (
            "set -euo pipefail\n"
            f"if [ -f {shlex.quote(self.env_file)} ]; then set -a; source {shlex.quote(self.env_file)}; set +a; fi\n"
            f"cd {shlex.quote(self.app_dir)}\n"
            f"{script}\n"
        )
        if self.is_remote:
            cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ServerAliveInterval=30",
                self.ssh_target,
                "bash",
                "-s",
            ]
        else:
            cmd = ["bash", "-s"]

        log.debug("Running Spark studio command (remote=%s)", self.is_remote)
        proc = subprocess.run(
            cmd,
            input=wrapped,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout + "\n" + proc.stderr).strip().splitlines()[-25:])
            raise RuntimeError(f"Spark Studio job failed (exit {proc.returncode}):\n{tail}")
        return proc.stdout

    def _upload(self, local_path: Path, remote_dir: str) -> str:
        remote_name = f"{uuid.uuid4().hex[:8]}_{local_path.name}"
        remote_path = f"{remote_dir}/{remote_name}"
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", str(local_path), f"{self.ssh_target}:{remote_path}"],
            check=True,
            timeout=120,
        )
        return remote_path

    def _download(self, remote_path: str, local_path: Path) -> Path:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", f"{self.ssh_target}:{remote_path}", str(local_path)],
            check=True,
            timeout=180,
        )
        return local_path

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        image_model = self.settings.image_model or "flux3k-fast"
        if self.is_remote:
            rdir = f"{self.remote_tmp}/img_{run_id}"
            rout = f"{rdir}/out.png"
            rprompt = f"{rdir}/prompt.txt"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            script = (
                f"cat <<'__PAWN_PROMPT__' > {shlex.quote(rprompt)}\n{prompt}\n__PAWN_PROMPT__\n"
                f"{shlex.quote(self.python_bin)} spark/spark_generate.py image "
                f"--model {shlex.quote(image_model)} "
                f"--prompt-file {shlex.quote(rprompt)} "
                f"--width {int(width)} --height {int(height)} "
                f"--seed {int(seed)} -o {shlex.quote(rout)}"
            )
            try:
                out = self._run_shell(script, timeout=600)
                log.info("Generated image %s: %s", output_path.name, out.strip().splitlines()[-1] if out.strip() else "ok")
                self._download(rout, output_path)
            finally:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
            return output_path

        prompt_file = output_path.with_suffix(".prompt.txt")
        prompt_file.write_text(prompt, encoding="utf-8")
        try:
            script = (
                f"{shlex.quote(self.python_bin)} spark/spark_generate.py image "
                f"--model {shlex.quote(image_model)} "
                f"--prompt-file {shlex.quote(str(prompt_file))} "
                f"--width {int(width)} --height {int(height)} "
                f"--seed {int(seed)} -o {shlex.quote(str(output_path))}"
            )
            self._run_shell(script, timeout=600)
        finally:
            prompt_file.unlink(missing_ok=True)
        return output_path

    def edit_image(
        self,
        reference_images: list[Path],
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        if not reference_images:
            return self.generate_image(prompt, output_path, width=width, height=height, seed=seed)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        image_model = self.settings.image_model or "flux3k-fast"
        if self.is_remote:
            rdir = f"{self.remote_tmp}/edit_{run_id}"
            rout = f"{rdir}/out.png"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                remote_refs = [self._upload(p, rdir) for p in reference_images]
                img_flags = " ".join(f"--image {shlex.quote(rp)}" for rp in remote_refs)
                script = (
                    f"{shlex.quote(self.python_bin)} spark/spark_edit.py "
                    f"--model {shlex.quote(image_model)} "
                    f"{img_flags} "
                    f"--prompt {shlex.quote(prompt)} "
                    f"--width {int(width)} --height {int(height)} "
                    f"--seed {int(seed)} -o {shlex.quote(rout)}"
                )
                out = self._run_shell(script, timeout=600)
                log.info("Edited keyframe %s: %s", output_path.name, out.strip().splitlines()[-1] if out.strip() else "ok")
                self._download(rout, output_path)
            finally:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
            return output_path

        img_flags = " ".join(f"--image {shlex.quote(str(p))}" for p in reference_images)
        script = (
            f"{shlex.quote(self.python_bin)} spark/spark_edit.py "
            f"--model {shlex.quote(image_model)} "
            f"{img_flags} "
            f"--prompt {shlex.quote(prompt)} "
            f"--width {int(width)} --height {int(height)} "
            f"--seed {int(seed)} -o {shlex.quote(str(output_path))}"
        )
        self._run_shell(script, timeout=600)
        return output_path

    def generate_video(
        self,
        prompt: str,
        output_path: Path,
        *,
        first_frame: Path | None = None,
        ref_images: list[Path] | None = None,
        ref_audio: Path | None = None,
        width: int = 864,
        height: int = 480,
        frames: int = 124,
        steps: int = 8,
        seed: int = 0,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        valid_frames = nearest_valid_frames(frames)
        run_id = uuid.uuid4().hex[:8]
        vmode = self.settings.video_mode
        lora_spec = self.settings.video_lora

        def _build_flags(rprompt: str, rout: str, upload_fn) -> list[str]:
            flags = [
                f"--prompt-file {shlex.quote(rprompt)}",
                f"--width {int(width)}",
                f"--height {int(height)}",
                f"--frames {int(valid_frames)}",
                f"--seed {int(seed)}",
                f"-o {shlex.quote(rout)}",
            ]
            if lora_spec:
                flags.append(f"--lora {shlex.quote(lora_spec)}")
            if ref_images or ref_audio:
                ref_mode = "turbo" if vmode == "ref2va_turbo" else "full"
                flags.append(f"--ref-mode {ref_mode}")
                if ref_mode == "turbo":
                    flags.append("--steps 4")
                for rp in ref_images or []:
                    flags.append(f"--ref {shlex.quote(upload_fn(rp))}")
                if ref_audio:
                    flags.append(f"--ref-audio {shlex.quote(upload_fn(ref_audio))}")
            else:
                flags.append(f"--steps {int(steps)}")
                if first_frame:
                    flags.append(f"--first-frame {shlex.quote(upload_fn(first_frame))}")
            return flags

        if self.is_remote:
            rdir = f"{self.remote_tmp}/vid_{run_id}"
            rout = f"{rdir}/out.mp4"
            rprompt = f"{rdir}/prompt.txt"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                flags = _build_flags(rprompt, rout, lambda p: self._upload(p, rdir))
                script = (
                    f"cat <<'__PAWN_PROMPT__' > {shlex.quote(rprompt)}\n{prompt}\n__PAWN_PROMPT__\n"
                    f"{shlex.quote(self.python_bin)} spark/spark_generate.py video {' '.join(flags)}"
                )
                out = self._run_shell(script, timeout=1800)
                log.info("Rendered video %s: %s", output_path.name, out.strip().splitlines()[-1] if out.strip() else "ok")
                self._download(rout, output_path)
            finally:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
            return output_path

        prompt_file = output_path.with_suffix(".prompt.txt")
        prompt_file.write_text(prompt, encoding="utf-8")
        try:
            flags = _build_flags(str(prompt_file), str(output_path), lambda p: str(p))
            script = f"{shlex.quote(self.python_bin)} spark/spark_generate.py video {' '.join(flags)}"
            self._run_shell(script, timeout=1800)
        finally:
            prompt_file.unlink(missing_ok=True)
        return output_path

    def generate_music(self, caption: str, output_path: Path, *, seconds: float = 12.0, seed: int = 7) -> Path:
        """Generate authentic Vegas blues-rock bumper music using MiniMax Music 3 on DGX Spark."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        if self.is_remote:
            rdir = f"{self.remote_tmp}/music_{run_id}"
            rout = f"{rdir}/out.wav"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                script = (
                    f"{shlex.quote(self.python_bin)} spark/spark_generate.py music "
                    f"--caption {shlex.quote(caption)} --seconds {float(seconds):.1f} "
                    f"--seed {int(seed)} -o {shlex.quote(rout)}"
                )
                self._run_shell(script, timeout=600)
                self._download(rout, output_path)
            finally:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
            return output_path

        script = (
            f"{shlex.quote(self.python_bin)} spark/spark_generate.py music "
            f"--caption {shlex.quote(caption)} --seconds {float(seconds):.1f} "
            f"--seed {int(seed)} -o {shlex.quote(str(output_path))}"
        )
        self._run_shell(script, timeout=600)
        return output_path

    def synthesize_voices_batch(self, takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batch-synthesize dialogue WAVs via Fish Audio Drama 3 (single 18s load for all shots!).

        Each item in `takes` is:
            {"text": str, "output_path": Path, "seed": int,
             "ref_audio": Path | None, "ref_text": str | None}
        Returns list of {"output_path": Path, "audio_s": float}.
        """
        if not takes:
            return []

        run_id = uuid.uuid4().hex[:8]
        rdir = f"{self.remote_tmp}/voice_{run_id}"
        if self.is_remote:
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")

        requests_payload: list[dict[str, Any]] = []
        output_pairs: list[tuple[str, Path]] = []
        uploaded_refs: dict[str, str] = {}

        try:
            for idx, take in enumerate(takes):
                local_out = Path(take["output_path"])
                local_out.parent.mkdir(parents=True, exist_ok=True)
                target_wav = f"{rdir}/take_{idx:02d}.wav" if self.is_remote else str(local_out)
                output_pairs.append((target_wav, local_out))
                req: dict[str, Any] = {
                    "text": f"<|speaker:0|>{str(take['text']).strip()}",
                    "wav": target_wav,
                    "seed": int(take.get("seed", 42 + idx)),
                    "temperature": float(take.get("temperature", 0.9)),
                    "top_k": int(take.get("top_k", 30)),
                    "top_p": float(take.get("top_p", 0.9)),
                    "max_frames": 450,
                }
                ref_audio = take.get("ref_audio")
                ref_text = (take.get("ref_text") or "").strip()
                if ref_audio and Path(ref_audio).is_file():
                    ref_key = str(Path(ref_audio).resolve())
                    if self.is_remote:
                        if ref_key not in uploaded_refs:
                            uploaded_refs[ref_key] = self._upload(Path(ref_audio), rdir)
                        req["ref_audio"] = uploaded_refs[ref_key]
                    else:
                        req["ref_audio"] = ref_key
                    if ref_text:
                        req["ref_text"] = ref_text
                requests_payload.append(req)

            jsonl_blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests_payload) + "\n"
            # Stop ComfyUI first so Drama 3 (42 GB) has full headroom on GB10, run batch, then exit cleanly
            script = (
                "bash spark/comfy.sh stop >/dev/null 2>&1 || true\n"
                "DRAMA_DIR=\"${PREFIX:-/opt/imagination-studio/runtime}/drama3\"\n"
                "DRAMA_BIN=\"${DRAMA3_CUDA_BIN:-$DRAMA_DIR/bin/drama3-generate}\"\n"
                "DRAMA_LIB=\"${DRAMA3_CUDA_LIB:-$DRAMA_DIR/lib}\"\n"
                "DRAMA_MODEL=\"${DRAMA3_CUDA_MODEL:-$HOME/models/drama-3}\"\n"
                "DRAMA_CODEC=\"${DRAMA3_CUDA_CODEC:-$DRAMA_DIR/codec-v1.safetensors}\"\n"
                "export LD_LIBRARY_PATH=\"$DRAMA_LIB:${LD_LIBRARY_PATH:-}\"\n"
                "\"$DRAMA_BIN\" --model \"$DRAMA_MODEL\" --codec \"$DRAMA_CODEC\" --serve 1 <<'__DRAMA3_BATCH__'\n"
                f"{jsonl_blob}"
                "__DRAMA3_BATCH__\n"
            )
            out = self._run_shell(script, timeout=600)
            answers: list[dict[str, Any]] = []
            for line in out.splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        parsed = json.loads(line)
                        if "audio_s" in parsed or "frames" in parsed or "wav" in parsed:
                            answers.append(parsed)
                    except json.JSONDecodeError:
                        pass

            results: list[dict[str, Any]] = []
            for idx, (remote_wav, local_out) in enumerate(output_pairs):
                if self.is_remote:
                    self._download(remote_wav, local_out)
                audio_s = float(answers[idx].get("audio_s", 5.0)) if idx < len(answers) else 5.0
                log.info("Drama 3 synthesized %s (%.2fs)", local_out.name, audio_s)
                results.append({"output_path": local_out, "audio_s": audio_s})
            return results
        finally:
            if self.is_remote:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
