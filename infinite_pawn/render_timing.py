"""Wall-clock episode timing across saved clips and producer restarts."""

from collections.abc import Sequence
from pathlib import Path
from statistics import median
import subprocess
import time


def render_started_at(work: Path) -> float | None:
    try:
        return float((work / ".render-started").read_text())
    except (OSError, ValueError):
        pass
    if not work.is_dir():
        return None
    # Older workspaces have no marker. Scratch preserves their original creation time.
    if not work.is_symlink():
        try:
            birth = int(subprocess.check_output(["stat", "-c", "%W", "--", str(work)], stderr=subprocess.DEVNULL))
            if birth > 0:
                return float(birth)
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    # In joint video/audio mode this directory is created at startup and stays empty.
    # Its mtime is also preserved when the finished workspace moves to the NAS.
    voices = work / "voices"
    try:
        if not any(voices.iterdir()):
            return voices.stat().st_mtime
    except OSError:
        pass
    return None


def mark_render_start(work: Path) -> float:
    work.mkdir(parents=True, exist_ok=True)
    started = render_started_at(work) or time.time()
    try:
        with (work / ".render-started").open("x") as marker:
            marker.write(str(started))
    except FileExistsError:
        pass
    return started


def clip_save_times(work: Path) -> list[float]:
    saved = []
    for clip in (work / "clips").glob("shot_*.mp4"):
        try:
            saved.append(clip.stat().st_mtime)
        except FileNotFoundError:
            continue
    return sorted(saved)


def shot_pace(saved: Sequence[float]) -> float | None:
    gaps = [b - a for a, b in zip(saved, saved[1:]) if b > a]
    return median(gaps) if gaps else None
