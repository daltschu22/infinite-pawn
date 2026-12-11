"""Read-only checks on generated takes and the actual MP4 delivered to playout."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path
import re
import subprocess

log = logging.getLogger(__name__)
FPS = 24
SEGMENT_FRAMES = 4 * FPS


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def streams(path: Path) -> tuple[dict, dict]:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    tracks = json.loads(result.stdout)["streams"]
    video = next((t for t in tracks if t["codec_type"] == "video"), None)
    audio = next((t for t in tracks if t["codec_type"] == "audio"), None)
    if not video or not audio:
        raise ValueError(f"{path.name}: missing video or audio stream")
    return video, audio


def picture_frames(video: dict) -> int:
    duration = float(video["duration"])
    if video.get("avg_frame_rate") == "24/1" and video.get("nb_frames"):
        return int(video["nb_frames"])
    return round(duration * FPS)


def can_copy_video(path: Path, video: dict, seconds: int) -> bool:
    """Only stream-copy masters with an actual keyframe on every HLS boundary."""
    if video.get("codec_name") != "h264" or video.get("pix_fmt") != "yuv420p":
        return False
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "packet=pts_time,flags", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    packets = json.loads(probe.stdout)["packets"]
    if not packets or not seconds:
        return False
    pts = sorted((float(pkt["pts_time"]), "K" in pkt["flags"]) for pkt in packets)
    return all(abs(t - i / FPS) < 0.001 and (i % (FPS * seconds) != 0 or key)
               for i, (t, key) in enumerate(pts))


def check_media(path: Path, *, master_frames: int | None = None) -> None:
    """Decode both streams. Reject broken, black or silent media, warn on peak overload."""
    video, audio = streams(path)
    duration, sound = float(video["duration"]), float(audio["duration"])
    if (not all(math.isfinite(t) and t > 0 for t in (duration, sound))
            or abs(duration - sound) > (0.08 if master_frames is not None else 0.8)):
        raise ValueError(f"{path.name}: invalid A/V durations {duration:.3f}/{sound:.3f}")
    if master_frames is not None:
        if not can_copy_video(path, video, SEGMENT_FRAMES // FPS):
            raise ValueError(f"{path.name}: missing aligned HLS keyframes or uneven video timestamps")
        if int(video["nb_frames"]) != master_frames or abs(duration - master_frames / FPS) > 0.002:
            raise ValueError(f"{path.name}: expected {master_frames} frames at {FPS} fps, "
                             f"got {video['nb_frames']} in {duration:.4f}s")
    # Downmix before measurement, just as the dialogue mixer does. A silent channel
    # pair or phase-cancelled stereo must not be concealed by the music bed.
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-xerror", "-threads", "2",
         "-i", str(path), "-map", "0:v:0", "-map", "0:a:0",
         "-vf", "scale=160:-2,blackdetect=d=0.5:pic_th=0.99",
         "-af", "aformat=channel_layouts=mono,volumedetect", "-f", "null", "-"],
        capture_output=True, text=True, timeout=max(60, duration * 3),
    )
    if result.returncode:
        raise ValueError(f"{path.name}: decode failed: {result.stderr[-350:]}")
    rms = re.search(r"mean_volume: ([-.\d]+) dB", result.stderr)
    if not rms or float(rms[1]) < -55:
        raise ValueError(f"{path.name}: no usable audio signal")
    if any(float(t) > duration * 0.95 for t in re.findall(r"black_duration:([.\d]+)", result.stderr)):
        raise ValueError(f"{path.name}: picture is black")
    peak = re.search(r"histogram_0db: (\d+)", result.stderr)
    if peak and int(peak[1]) > sound * int(audio["sample_rate"]) * 0.001:
        log.warning("%s: frequent peaks within 1 dB of full scale, check for clipping", path.name)
