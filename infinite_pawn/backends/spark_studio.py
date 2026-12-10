"""DGX Spark Imagination Studio / TensorFold backend (Qwen-Image-2.1-Turbo + FastH3 / Ref2VA)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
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
        pending = local_path.with_name(f".{local_path.name}.{uuid.uuid4().hex}.part")
        try:
            subprocess.run(
                ["scp", "-q", "-o", "BatchMode=yes", f"{self.ssh_target}:{remote_path}", str(pending)],
                check=True,
                timeout=180,
            )
            pending.replace(local_path)
        finally:
            pending.unlink(missing_ok=True)
        return local_path

    def _upload_text(self, text: str, filename: str, remote_dir: str) -> str:
        """Upload untrusted text safely as a file via scp (never interpolated into a shell heredoc!)."""
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=f"_{filename}", delete=False) as tf:
            tf.write(text)
            local_tmp = Path(tf.name)
        try:
            return self._upload(local_tmp, remote_dir)
        finally:
            local_tmp.unlink(missing_ok=True)

    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        image_model = self.settings.image_model or "flux3k-fast"
        if self.is_remote:
            rdir = f"{self.remote_tmp}/img_{run_id}"
            rout = f"{rdir}/out.png"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                rprompt = self._upload_text(prompt, "prompt.txt", rdir)
                script = (
                    f"{shlex.quote(self.python_bin)} spark/spark_generate.py image "
                    f"--model {shlex.quote(image_model)} "
                    f"--prompt-file {shlex.quote(rprompt)} "
                    f"--width {int(width)} --height {int(height)} "
                    f"--seed {int(seed)} -o {shlex.quote(rout)}"
                )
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

        output_path = Path(output_path).resolve()
        resolved_refs = [Path(p).resolve() for p in reference_images]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        image_model = self.settings.image_model or "flux3k-fast"
        if self.is_remote:
            rdir = f"{self.remote_tmp}/edit_{run_id}"
            rout = f"{rdir}/out.png"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                remote_refs = [self._upload(p, rdir) for p in resolved_refs]
                rprompt = self._upload_text(prompt, "prompt.txt", rdir)
                img_flags = " ".join(f"--image {shlex.quote(rp)}" for rp in remote_refs)
                script = (
                    f"PROMPT_TEXT=$(< {shlex.quote(rprompt)})\n"
                    f"{shlex.quote(self.python_bin)} spark/spark_edit.py "
                    f"--model {shlex.quote(image_model)} "
                    f"{img_flags} "
                    f"--prompt \"$PROMPT_TEXT\" "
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

        prompt_file = output_path.with_suffix(".prompt.txt")
        prompt_file.write_text(prompt, encoding="utf-8")
        try:
            img_flags = " ".join(f"--image {shlex.quote(str(p))}" for p in resolved_refs)
            script = (
                f"PROMPT_TEXT=$(< {shlex.quote(str(prompt_file))})\n"
                f"{shlex.quote(self.python_bin)} spark/spark_edit.py "
                f"--model {shlex.quote(image_model)} "
                f"{img_flags} "
                f"--prompt \"$PROMPT_TEXT\" "
                f"--width {int(width)} --height {int(height)} "
                f"--seed {int(seed)} -o {shlex.quote(str(output_path))}"
            )
            self._run_shell(script, timeout=600)
        finally:
            prompt_file.unlink(missing_ok=True)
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
        keep_server_warm: bool = False,
    ) -> Path:
        output_path = Path(output_path).resolve()
        first_frame = Path(first_frame).resolve() if first_frame else None
        ref_images = [Path(p).resolve() for p in ref_images] if ref_images else None
        ref_audio = Path(ref_audio).resolve() if ref_audio else None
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

        def _video_command(flags: list[str]) -> str:
            if keep_server_warm and (ref_images or ref_audio):
                # Keep ComfyUI warm across consecutive shots using the exact same Ref2VA + LoRA
                # (skips ~75s server kill, 68 GB weight reload, and 37s LoRA re-merge on shots 2..N).
                # Falls back cleanly to Studio's normal fresh_server() if ComfyUI isn't up or holds another family.
                return (
                    f"{shlex.quote(self.python_bin)} -u - video {' '.join(flags)} <<'__WARM_REF2VA__'\n"
                    "import sys\n"
                    "sys.path.insert(0, 'spark')\n"
                    "import spark_generate as sg\n"
                    "_orig_fresh = sg.fresh_server\n"
                    "_orig_ensure = sg.ensure_server\n"
                    "def _warm_fresh(why=''):\n"
                    "    last = sg.side('kind').read_text().strip() if sg.side('kind').exists() else ''\n"
                    "    if sg.up() and last.startswith('ref2va-'):\n"
                    "        print('[infinite-pawn] Keeping warm Ref2VA+LoRA ComfyUI server loaded', flush=True)\n"
                    "        return\n"
                    "    _orig_fresh(why)\n"
                    "def _warm_ensure(kind='video'):\n"
                    "    last = sg.side('kind').read_text().strip() if sg.side('kind').exists() else ''\n"
                    "    if kind == 'ref2va' and sg.up() and last.startswith('ref2va-'):\n"
                    "        return\n"
                    "    _orig_ensure(kind)\n"
                    "sg.fresh_server = _warm_fresh\n"
                    "sg.ensure_server = _warm_ensure\n"
                    "sg.progress_file.on_cancel()\n"
                    "try:\n"
                    "    sg.main()\n"
                    "except BaseException as err:\n"
                    "    sg.progress_file.stopped_by(err)\n"
                    "    raise\n"
                    "__WARM_REF2VA__"
                )
            return f"{shlex.quote(self.python_bin)} spark/spark_generate.py video {' '.join(flags)}"

        if self.is_remote:
            rdir = f"{self.remote_tmp}/vid_{run_id}"
            rout = f"{rdir}/out.mp4"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                rprompt = self._upload_text(prompt, "prompt.txt", rdir)
                flags = _build_flags(rprompt, rout, lambda p: self._upload(p, rdir))
                script = _video_command(flags)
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
            script = _video_command(flags)
            self._run_shell(script, timeout=1800)
        finally:
            prompt_file.unlink(missing_ok=True)
        return output_path

    def generate_music(
        self,
        caption: str,
        output_path: Path,
        *,
        lyrics: str = "",
        seconds: float = 16.0,
        seed: int = 7,
    ) -> Path:
        """Generate authentic Vegas blues-rock instrumental music using MiniMax Music 3 on DGX Spark."""
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:8]
        if self.is_remote:
            rdir = f"{self.remote_tmp}/music_{run_id}"
            rout = f"{rdir}/out.wav"
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
            try:
                rcaption = self._upload_text(caption, "caption.txt", rdir)
                rlyrics = self._upload_text(lyrics, "lyrics.txt", rdir)
                script = (
                    f"{shlex.quote(self.python_bin)} spark/spark_generate.py music "
                    f"--caption-file {shlex.quote(rcaption)} --lyrics-file {shlex.quote(rlyrics)} "
                    f"--seconds {float(seconds):.1f} --seed {int(seed)} -o {shlex.quote(rout)}"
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

        cap_file = output_path.with_suffix(".caption.txt")
        lyr_file = output_path.with_suffix(".lyrics.txt")
        cap_file.write_text(caption, encoding="utf-8")
        lyr_file.write_text(lyrics, encoding="utf-8")
        try:
            script = (
                f"{shlex.quote(self.python_bin)} spark/spark_generate.py music "
                f"--caption-file {shlex.quote(str(cap_file))} --lyrics-file {shlex.quote(str(lyr_file))} "
                f"--seconds {float(seconds):.1f} --seed {int(seed)} -o {shlex.quote(str(output_path))}"
            )
            self._run_shell(script, timeout=600)
        finally:
            cap_file.unlink(missing_ok=True)
            lyr_file.unlink(missing_ok=True)
        return output_path

    def synthesize_voices_batch(self, takes: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Batch-synthesize dialogue WAVs via Fish Audio Drama 3 (single ~18s load for all shots!).

        Normalizes every ref_audio to 44.1 kHz mono 16-bit WAV (required by Drama 3's CUDA codec),
        reads JSON responses from stderr, detects/retries Drama 3 silent stalls inside the same
        loaded server, and trims trailing silence to a clean [2.15s, 14.5s] WAV.

        Each item in `takes` is:
            {"text": str, "output_path": Path, "seed": int,
             "ref_audio": Path | None, "ref_text": str | None}
        Returns list of {"output_path": Path, "audio_s": float, "retries": int}.
        """
        if not takes:
            return []

        run_id = uuid.uuid4().hex[:8]
        rdir = f"{self.remote_tmp}/voice_{run_id}"
        local_work: Path | None = None
        if self.is_remote:
            self._run_shell(f"mkdir -p {shlex.quote(rdir)}")
        else:
            local_work = Path(takes[0]["output_path"]).resolve().parent / f".drama3_{run_id}"
            local_work.mkdir(parents=True, exist_ok=True)
            rdir = str(local_work)

        jobs_payload: list[dict[str, Any]] = []
        output_pairs: list[tuple[str, Path]] = []
        uploaded_refs: dict[str, str] = {}

        try:
            for idx, take in enumerate(takes):
                local_out = Path(take["output_path"]).resolve()
                local_out.parent.mkdir(parents=True, exist_ok=True)
                target_wav = f"{rdir}/take_{idx:02d}.wav" if self.is_remote else str(local_out)
                output_pairs.append((target_wav, local_out))
                clean_text = " ".join(str(take["text"]).split())
                word_count = max(1, len(clean_text.split()))
                max_frames = max(120, min(280, int(word_count * 12 + 55)))
                req: dict[str, Any] = {
                    "text": f"<|speaker:0|>{clean_text}",
                    "plain_text": clean_text,
                    "speaker_key": str(take.get("speaker_key") or ""),
                    "wav": target_wav,
                    "seed": int(take.get("seed", 42 + idx)),
                    "temperature": float(take.get("temperature", 1.0)),
                    "top_k": int(take.get("top_k", 30)),
                    "top_p": float(take.get("top_p", 0.9)),
                    "max_frames": max_frames,
                }
                ref_audio = take.get("ref_audio")
                ref_text = " ".join(str(take.get("ref_text") or "").split())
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
                jobs_payload.append(req)

            jobs_json = json.dumps(jobs_payload, ensure_ascii=False)
            runner_py = r'''
import json, math, os, shutil, struct, subprocess, sys, wave

work_dir = sys.argv[1]
with open(sys.argv[2], "r", encoding="utf-8") as fh:
    jobs = json.load(fh)
drama_dir = os.environ.get("PREFIX", "/opt/imagination-studio/runtime") + "/drama3"
drama_bin = os.environ.get("DRAMA3_CUDA_BIN", drama_dir + "/bin/drama3-generate")
drama_lib = os.environ.get("DRAMA3_CUDA_LIB", drama_dir + "/lib")
drama_model = os.environ.get("DRAMA3_CUDA_MODEL", os.path.expanduser("~/models/drama-3"))
drama_codec = os.environ.get("DRAMA3_CUDA_CODEC", drama_dir + "/codec-v1.safetensors")

def wav_stats(path):
    with wave.open(path, "rb") as w:
        rate, ch, width, nframes = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(nframes)
    dur = nframes / float(rate) if rate else 0.0
    if width != 2 or not rate or not nframes:
        return dur, None, 0.0
    step = ch * 2
    samples = struct.unpack(f"<{len(raw)//2}h", raw)
    if ch > 1:
        mono = [sum(samples[i:i+ch]) / ch for i in range(0, len(samples) - ch + 1, ch)]
    else:
        mono = samples
    win = max(1, rate // 20)  # 50 ms
    thresh = 32768.0 * (10.0 ** (-36.0 / 20.0))
    voiced = quiet = 0
    last_voiced_idx = 0
    total_wins = len(mono) // win
    win_dbs = []
    for idx in range(total_wins):
        chunk = mono[idx*win:(idx+1)*win]
        rms = math.sqrt(sum(s*s for s in chunk) / win)
        win_dbs.append(20.0 * math.log10(max(1e-6, rms / 32768.0)))
        if rms >= thresh:
            voiced += 1
            quiet = 0
            last_voiced_idx = idx + 1
        else:
            quiet += 1
            if voiced >= 12 and quiet * 0.05 >= 4.0:
                return dur, round((idx + 1 - quiet) * 0.05, 2), round(voiced * 0.05, 2)
    # Detect constant-amplitude hum/drone hallucinations (e.g. >3s of flat +/-1.5dB steady tone after speech)
    if len(win_dbs) >= 80:
        tail = win_dbs[-60:]  # last 3.0 seconds
        mean_db = sum(tail) / len(tail)
        std_db = math.sqrt(sum((d - mean_db) ** 2 for d in tail) / len(tail))
        if mean_db > -45.0 and std_db < 1.8:
            # Find where the steady flat drone started
            drone_idx = len(win_dbs) - 60
            while drone_idx > 12 and abs(win_dbs[drone_idx - 1] - mean_db) < 2.5:
                drone_idx -= 1
            return dur, round(drone_idx * 0.05, 2), round(drone_idx * 0.05, 2)
    stall_at = round((total_wins - quiet) * 0.05, 2) if (voiced >= 12 and quiet * 0.05 >= 2.6) else None
    return dur, stall_at, round(last_voiced_idx * 0.05, 2)

# Convert all reference clips to 44.1 kHz mono 16-bit WAV (required by drama3-generate)
clean_refs = {}
for idx, req in enumerate(jobs):
    src = req.get("ref_audio")
    if src and src not in clean_refs:
        dst = os.path.join(work_dir, f"ref_{len(clean_refs):02d}.wav")
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y", "-i", src, "-vn",
                "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", dst,
            ],
            check=True,
        )
        clean_refs[src] = dst
    if src:
        req["ref_audio"] = clean_refs[src]

env = dict(os.environ)
env["LD_LIBRARY_PATH"] = drama_lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
proc = subprocess.Popen(
    [drama_bin, "--model", drama_model, "--codec", drama_codec, "--serve", "1"],
    stdin=subprocess.PIPE,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
    env=env,
)

def ask(req):
    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stderr.readline()
        if not line:
            raise RuntimeError("drama3-generate exited unexpectedly before replying")
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "wav" in obj or "audio_s" in obj or "frames" in obj or "error" in obj:
                    if obj.get("error"):
                        raise RuntimeError(f"drama3-generate error: {obj['error']}")
                    return obj
            except json.JSONDecodeError:
                pass

results = []
chained_voices = {}  # speaker_key -> (wav_path, plain_text) for consistent guest voices across shots
try:
    for idx, req in enumerate(jobs):
        out_wav = req["wav"]
        speaker_key = req.pop("speaker_key", "")
        plain_text = req.pop("plain_text", "")
        if not req.get("ref_audio") and speaker_key and speaker_key in chained_voices:
            c_wav, c_txt = chained_voices[speaker_key]
            req["ref_audio"] = c_wav
            if c_txt:
                req["ref_text"] = c_txt
        ans = ask(req)
        dur, stall_at, voiced_end = wav_stats(out_wav)
        hit_cap = (ans.get("eos") is False)
        retries = 0
        best_score = (0 if (stall_at is not None or hit_cap) else 1, -abs(dur - max(2.8, len(plain_text.split()) / 2.6)))
        while (stall_at is not None or hit_cap or voiced_end < 1.2) and retries < 4:
            retries += 1
            alt_wav = out_wav + f".try{retries}.wav"
            alt_temp = min(1.15, float(req.get("temperature", 1.0)) + (0.05 if retries >= 3 else 0.0))
            alt_text = req["text"]
            if retries >= 3 and ". " in alt_text:
                # Smooth choppy 2-word lead-in periods ("It ran. Original...") that can trigger early Drama 3 EOS
                alt_text = alt_text.replace(". ", ", ", 1)
            alt_req = dict(req, text=alt_text, wav=alt_wav, seed=int(req["seed"]) + retries * 17, temperature=alt_temp)
            alt_ans = ask(alt_req)
            alt_dur, alt_stall, alt_voiced = wav_stats(alt_wav)
            alt_cap = (alt_ans.get("eos") is False)
            alt_score = (0 if (alt_stall is not None or alt_cap) else 1, -abs(alt_dur - max(2.8, len(plain_text.split()) / 2.6)))
            if alt_score > best_score:
                shutil.move(alt_wav, out_wav)
                ans, dur, stall_at, voiced_end, hit_cap = alt_ans, alt_dur, alt_stall, alt_voiced, alt_cap
                best_score = alt_score
            else:
                os.unlink(alt_wav)

        if voiced_end < 1.0 or stall_at is not None or hit_cap:
            raise RuntimeError(
                f"Drama 3 take {idx} failed voice quality check after {retries} retries "
                f"(dur={dur:.2f}s, voiced={voiced_end:.2f}s, stall={stall_at}, eos={ans.get('eos')})"
            )

        # Trim trailing silence/stall cleanly and clamp to Ref2VA's safe [2.15, 14.5]s window
        trimmed = out_wav + ".trim.wav"
        af = "areverse,silenceremove=start_periods=1:start_duration=0.05:start_threshold=-38dB,areverse,apad=pad_dur=0.22"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", out_wav, "-af", af, "-t", "14.5", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", trimmed],
            check=True,
        )
        t_dur, _, _ = wav_stats(trimmed)
        if t_dur < 2.15:
            padded = out_wav + ".pad.wav"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", trimmed, "-af", f"apad=whole_dur=2.20", "-ac", "1", "-ar", "44100", "-c:a", "pcm_s16le", padded],
                check=True,
            )
            shutil.move(padded, trimmed)
            t_dur, _, _ = wav_stats(trimmed)
        shutil.move(trimmed, out_wav)
        if speaker_key and not req.get("ref_audio") and speaker_key not in chained_voices:
            chained_voices[speaker_key] = (out_wav, plain_text)
        results.append({
            "audio_s": round(t_dur, 3),
            "raw_s": round(dur, 3),
            "stalled": stall_at is not None,
            "retries": retries,
        })
finally:
    try:
        proc.stdin.close()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()

print("PAWN_DRAMA3_RESULTS:" + json.dumps(results))
'''
            # Upload runner & jobs JSON safely as files (zero viewer text interpolated into shell!)
            if self.is_remote:
                r_runner = self._upload_text(runner_py, "run_drama3.py", rdir)
                r_jobs = self._upload_text(jobs_json, "jobs.json", rdir)
            else:
                r_runner = str(Path(rdir) / "run_drama3.py")
                r_jobs = str(Path(rdir) / "jobs.json")
                Path(r_runner).write_text(runner_py, encoding="utf-8")
                Path(r_jobs).write_text(jobs_json, encoding="utf-8")

            # Stop ComfyUI first so Drama 3 (42 GB) has full headroom on GB10, run batch, then exit cleanly
            script = (
                "bash spark/comfy.sh stop >/dev/null 2>&1 || true\n"
                f"{shlex.quote(self.python_bin)} {shlex.quote(r_runner)} {shlex.quote(rdir)} {shlex.quote(r_jobs)}\n"
            )
            out = self._run_shell(script, timeout=600)
            answers: list[dict[str, Any]] = []
            for line in out.splitlines():
                if line.startswith("PAWN_DRAMA3_RESULTS:"):
                    answers = json.loads(line.split("PAWN_DRAMA3_RESULTS:", 1)[1])

            results: list[dict[str, Any]] = []
            for idx, (remote_wav, local_out) in enumerate(output_pairs):
                if self.is_remote:
                    self._download(remote_wav, local_out)
                meta = answers[idx] if idx < len(answers) else {}
                audio_s = float(meta.get("audio_s", 5.0))
                retries = int(meta.get("retries", 0))
                log.info(
                    "Drama 3 synthesized %s (%.2fs, raw=%.2fs, retries=%d)",
                    local_out.name,
                    audio_s,
                    float(meta.get("raw_s", audio_s)),
                    retries,
                )
                results.append({"output_path": local_out, "audio_s": audio_s, "retries": retries})
            return results
        finally:
            if self.is_remote:
                subprocess.run(
                    ["ssh", "-o", "BatchMode=yes", self.ssh_target, f"rm -rf {shlex.quote(rdir)}"],
                    check=False,
                    timeout=30,
                )
            elif local_work is not None:
                shutil.rmtree(local_work, ignore_errors=True)
