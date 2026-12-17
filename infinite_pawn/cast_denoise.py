"""Run DeepFilterNet3 once per episode on the producer CPU, before adding music."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import Settings


RATE = 48000


def enabled(settings: Settings) -> bool:
    selected = settings.cast_denoise_lora
    return bool(selected and settings.video_mode.startswith("ref2va_")
                and Path(settings.video_lora).name.split(":")[0] == selected)


def check_installation(data_dir: Path) -> Path:
    root = data_dir / "cast-denoise"
    if not all((root / p).is_file() for p in (
        "venv/bin/python", "DeepFilterNet3/config.ini", "DeepFilterNet3/checkpoints/model_120.ckpt.best",
    )):
        raise RuntimeError("Cast denoising is enabled. Run scripts/setup-cast-denoise.sh on the producer.")
    return root


def clean_lines(data_dir: Path, lines: dict[int, tuple[Path, str, int]]) -> dict[int, bytes]:
    """Return mono float PCM for selected cuts. Leave the original clip files untouched."""
    if not lines:
        return {}
    root = check_installation(data_dir)
    logging.getLogger(__name__).info("Cleaning %d cast lines with DeepFilterNet3", len(lines))
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for index, (clip, speech, samples) in lines.items():
            output = Path(tmp) / f"{index}.pcm"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-i", str(clip), "-map", "0:a:0",
                "-af", f"{speech},pan=mono|c0=c0,aresample={RATE},apad,atrim=end_sample={samples}",
                "-f", "f32le", str(output),
            ], check=True, timeout=60)
            jobs.append(str(output))
        subprocess.run(
            [str(root / "venv/bin/python"), "-IB", __file__, str(root / "DeepFilterNet3"), *jobs],
            check=True, timeout=120 + 30 * len(lines),
        )
        result = {i: Path(path).read_bytes() for i, path in zip(lines, jobs, strict=True)}
        if any(len(result[i]) != samples * 4 for i, (_, _, samples) in lines.items()):
            raise ValueError("Cleaned dialogue length does not match picture")
        return result


def _worker(model_dir: str, files: list[str]) -> None:
    # Only the isolated environment imports the neural network and its dependencies.
    import numpy as np
    import torch
    from df.enhance import enhance, init_df

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model, state, _ = init_df(model_dir, log_level="WARNING", log_file=None)
    if state.sr() != RATE:
        raise ValueError("Unexpected DeepFilterNet sample rate")
    pad = RATE // 4
    for path in files:
        source = np.fromfile(path, dtype="<f4")
        # Give the filter context at both edges and compensate its processing delay.
        audio = torch.from_numpy(np.pad(source, (pad, pad), mode="reflect")[None, :])
        cleaned = enhance(model, state, audio, pad=True)[0].detach().cpu().numpy()[pad:-pad]
        if cleaned.shape != source.shape or not np.isfinite(cleaned).all() or not cleaned.any():
            raise ValueError(f"Invalid denoised cast audio in {path}")
        # Match the dry dialogue level, keeping the same peak headroom as the compositor.
        gain = np.linalg.norm(source) / np.linalg.norm(cleaned)
        cleaned *= min(gain, 10 ** (-2 / 20) / np.max(np.abs(cleaned)))
        cleaned.astype("<f4").tofile(path)


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2:])
