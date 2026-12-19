"""Strictly-local Producer Studio & Render Status dashboard (never exposed publicly)."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
import json
import logging
import math
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
from threading import Lock, Thread
import time
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import UUID
import wave

from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .backends import cast_refinement_enabled
from .config import Settings, load_show_bible
from .db import Store
from .render_timing import clip_save_times, render_started_at, shot_pace
from .shot_timing import frames_for_dialogue_ref2va
from .spark_mode import SparkModeClient
from .studio_jobs import StudioQueue, producer_processes
from .studio_traffic import station_traffic


log = logging.getLogger(__name__)

SHOT_RE = re.compile(r"\[(?P<ep>ep_[a-zA-Z0-9]+)\]\s+Rendering video\+audio\s+(?P<idx>\d+)/(?P<total>\d+)\s+\((?P<beat>[^,]+),\s+mode=[^,]+,\s+(?P<frames>\d+)f\):\s*(?P<line>.*)")
KF_RE = re.compile(r"\[(?P<ep>ep_[a-zA-Z0-9]+)\]\s+(?:Composing|Reusing).*?(?P<idx>\d+)/(?P<total>\d+)\s+\((?P<beat>[^)]+)\)")
SCRIPTED_RE = re.compile(r"Scripted\s+\[(?P<ep>ep_[a-zA-Z0-9]+)\]:\s*(?P<desc>.*)")


def _read_log_tail(log_path: Path, max_lines: int = 80) -> list[str]:
    if not log_path.is_file():
        return []
    try:
        # Read from the end so frequent status polls stay cheap as the producer log grows.
        with log_path.open("rb") as fh:
            offset = fh.seek(0, 2)
            chunks: deque[bytes] = deque()
            newlines = 0
            while offset and newlines <= max_lines:
                size = min(offset, 8192)
                offset -= size
                fh.seek(offset)
                chunk = fh.read(size)
                chunks.appendleft(chunk)
                newlines += chunk.count(b"\n")
            return b"".join(chunks).decode("utf-8", errors="replace").splitlines()[-max_lines:]
    except OSError:
        return []


def _parse_active_activity(log_lines: list[str], running: bool) -> dict[str, Any]:
    activity: dict[str, Any] = {
        "phase": "idle" if not running else "working",
        "episode_id": "",
        "shot_index": 0,
        "shot_total": 0,
        "beat": "",
        "dialogue": "",
        "last_event": log_lines[-1] if log_lines else "",
    }
    if not running:
        return activity

    for ln in reversed(log_lines):
        m = SHOT_RE.search(ln)
        if m:
            activity.update(
                phase="rendering_video",
                episode_id=m.group("ep"),
                shot_index=int(m.group("idx")),
                shot_total=int(m.group("total")),
                beat=m.group("beat"),
                dialogue=m.group("line").strip(),
            )
            return activity
        m_kf = KF_RE.search(ln)
        if m_kf:
            activity.update(
                phase="composing_keyframes",
                episode_id=m_kf.group("ep"),
                shot_index=int(m_kf.group("idx")),
                shot_total=int(m_kf.group("total")),
                beat=m_kf.group("beat"),
            )
            return activity
        if "Composed broadcast episode" in ln:
            activity["phase"] = "syncing"
            return activity
        if "Writing scripts with OpenAI" in ln or "Switching Spark to LLM mode" in ln or SCRIPTED_RE.search(ln):
            activity["phase"] = "writing_scripts"
            m_sc = SCRIPTED_RE.search(ln)
            if m_sc:
                activity["episode_id"] = m_sc.group("ep")
                activity["dialogue"] = m_sc.group("desc").strip()
            return activity
        if "Switching Spark to video mode" in ln:
            activity["phase"] = "switching_to_video"
            return activity
    return activity


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    try:
        for p in path.rglob("*"):
            if not p.is_symlink() and p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


@lru_cache(maxsize=32)
def _legacy_clip_times(directory: Path, shots: int) -> tuple[float | None, tuple[float, ...]]:
    saved = clip_save_times(directory)
    if not saved or len(saved) != shots:
        # Do not cache an unavailable archive or a workspace mid-transfer.
        raise FileNotFoundError(directory)
    return render_started_at(directory), tuple(saved)


def _read_timings(path: Path, episodes_dir: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        return []
    seen = set()
    for row in rows:
        ep_id = row["episode_id"]
        if ep_id in seen:
            row.setdefault("rebuild", True)
        seen.add(ep_id)

    recent = list(reversed(rows[-25:]))
    for row in recent:
        if "shot_sec" in row or row.get("rebuild"):
            continue
        try:
            started, saved = _legacy_clip_times(episodes_dir / row["episode_id"], row["shots"])
        except OSError:
            continue
        if saved[-1] > datetime.fromisoformat(row["finished_at"]).timestamp() + 1:
            continue
        row["shot_sec"] = shot_pace(saved)
        if started is not None and started <= saved[0]:
            row["first_clip_sec"] = saved[0] - started
            # An older worker measured only its final attempt. Completed clips span all attempts.
            if saved[-1] - started > row["render_sec"] + 1:
                row["render_sec"] = round(saved[-1] - started, 1)
                row["total_sec"] = round(row["render_sec"] + row["compose_sec"], 1)
    return recent


@lru_cache(maxsize=512)
def _shot_frames(script_json: str) -> tuple[tuple[int, int, str], ...]:
    return tuple(
        (shot["index"], frames_for_dialogue_ref2va(shot["dialogue"]),
         shot["speaker"] if shot["dialogue"].strip() else "")
        for shot in json.loads(script_json)["shots"]
    )


def _frame_rate(lines: list[str], video_mode: str, *, refined: bool = False) -> float | None:
    """Median wall seconds per frame from matching GPU renders."""
    samples = []
    started = {}
    for line in lines:
        message = SHOT_RE.search(line)
        try:
            if message:
                started[int(message["idx"])] = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f")
            if "Rendered video shot_" not in line or "[tensorfold] " not in line:
                continue
            if ("[AudioRefine]" in line) != refined:
                continue
            report = json.loads(line.rsplit("[tensorfold] ", 1)[1])
            if video_mode != f'{report["model"]}_{report["mode"]}':
                continue
            secs, frames = float(report["total_s"]), int(report["frames"])
            idx = int(line.split("Rendered video shot_", 1)[1].split("_", 1)[0])
            if idx in started:
                wall = (datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f") - started.pop(idx)).total_seconds()
                if secs <= wall < secs * 1.25:
                    secs = wall
            if math.isfinite(secs) and secs > 0 and frames > 0:
                samples.append(secs / frames)
        except (ValueError, TypeError, KeyError):
            continue
    return median(samples[-30:]) if samples else None


def _episode_clock(ep_dir: Path, shot_total: int, timings: list[dict[str, Any]],
                   shot_seconds: dict[int, float]) -> dict[str, Any]:
    started = render_started_at(ep_dir)
    saved = clip_save_times(ep_dir)
    recent = [row for row in timings if not row.get("rebuild")][:5]

    def recent_median(field: str) -> float | None:
        samples = [row[field] for row in recent if (row.get(field) or 0) > 0]
        return median(samples[:3]) if samples else None

    historical_pace = recent_median("shot_sec")
    live_pace = shot_pace(saved[-6:])
    pace = live_pace if len(saved) >= 4 and live_pace else historical_pace or live_pace
    compose = recent_median("compose_sec")
    finish = None
    remaining = max(0, shot_total - len(saved))
    if shot_total and not remaining and compose:
        finish = saved[-1] + compose
    elif remaining and pace:
        # An overdue shot can use up its own allowance, never the time for later shots.
        first_clip = recent_median("first_clip_sec")
        next_save = None
        if saved:
            next_save = saved[-1] + pace
        elif started and first_clip:
            next_save = started + first_clip
        if next_save is not None:
            finish = max(time.time(), next_save) + (remaining - 1) * pace + (compose or 0)
    if remaining and shot_seconds:
        saved_indices = {int(m[1]) for clip in (ep_dir / "clips").glob("shot_*.mp4")
                         if (m := re.match(r"shot_(\d+)_", clip.name))}
        todo = [secs for idx, secs in shot_seconds.items() if idx not in saved_indices]
        if todo and (saved or started):
            first = todo[0] if saved else max(recent_median("first_clip_sec") or 0, todo[0])
            finish = max(time.time(), (saved[-1] if saved else started) + first) + sum(todo[1:]) + (compose or 0)
    return {"clips_done": len(saved), "started_at": started, "estimated_finish_at": finish}


def _music_files(directory: Path) -> dict[str, Path]:
    """List recordings for Studio. Only top-level files are eligible for episode mixes."""
    tracks = {}
    for folder in (directory, directory / "previews", directory / "retired"):
        if folder != directory and folder.is_symlink():
            continue
        for path in sorted(folder.glob("bed_*.wav")):
            if not path.is_symlink() and path.is_file():
                tracks.setdefault(path.stem, path)
    return tracks


class BatchRequest(BaseModel):
    request_id: UUID
    count: int = Field(strict=True, ge=1, le=500)


def create_studio_app(
    settings: Settings | None = None, *, public_url: str = "https://besticandois.com", control_origin: str = ""
) -> FastAPI:
    cfg = settings or Settings.from_env()
    bible = load_show_bible(cfg.bible_path)
    store = Store(cfg.db_path, read_only=True)
    jobs = StudioQueue(cfg.db_path) if control_origin else None
    spark_mode = SparkModeClient(cfg.spark_mode_url)

    app = FastAPI(
        title="Infinite Pawn Local Studio",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # Lightweight caches so 5s UI polls never hammer Spark, disk, or public site
    live_cache: dict[str, Any] = {"ts": 0.0, "data": {}}
    storage_cache: dict[str, Any] = {"ts": 0.0, "data": {"checking": True}}
    storage_lock = Lock()

    traffic_lock = Lock()
    traffic_checked = float("-inf")
    traffic = None

    @app.get("/api/studio/traffic")
    def api_studio_traffic() -> dict:
        nonlocal traffic_checked, traffic
        if not cfg.coolify_ssh or not cfg.coolify_app_uuid:
            raise HTTPException(status_code=503, detail="Station logs unavailable")
        with traffic_lock:
            if time.monotonic() - traffic_checked >= 60:
                try:
                    traffic = station_traffic(cfg)
                except (OSError, ValueError, subprocess.SubprocessError):
                    traffic = None
                    log.warning("Could not read station traffic from the host")
                traffic_checked = time.monotonic()
            if traffic is None:
                raise HTTPException(status_code=503, detail="Station logs unavailable")
            return traffic

    @app.middleware("http")
    async def studio_access(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            if not jobs or request.method != "POST" or not request.url.path.startswith("/api/studio/batches"):
                return JSONResponse({"detail": "Method not allowed"}, status_code=405)
            if request.headers.get("origin") != control_origin or request.headers.get("host") != urlsplit(control_origin).netloc:
                return JSONResponse({"detail": "Open Studio on the home network to manage generation"}, status_code=403)
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "Expected JSON"}, status_code=415)
            size = request.headers.get("content-length", "")
            if not size.isdecimal() or int(size) > 2048:
                return JSONResponse({"detail": "Invalid request size"}, status_code=413)
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def _get_public_broadcast() -> dict[str, Any]:
        now = time.time()
        if now - live_cache["ts"] < 6.0 and live_cache["data"]:
            return live_cache["data"]
        info: dict[str, Any] = {"url": public_url, "reachable": False, "ready": 0, "now_playing": None, "up_next_title": ""}
        try:
            with urlopen(f"{public_url.rstrip('/')}/api/health", timeout=2.5) as resp:
                h = json.loads(resp.read().decode("utf-8"))
                info["reachable"] = bool(h.get("ok"))
                info["ready"] = int(h.get("ready") or 0)
            with urlopen(f"{public_url.rstrip('/')}/api/health/broadcast", timeout=2.5) as resp:
                info["on_air"] = bool(json.load(resp).get("ok"))
            with urlopen(f"{public_url.rstrip('/')}/api/live", timeout=2.5) as resp:
                lv = json.loads(resp.read().decode("utf-8"))
                info["now_playing"] = lv.get("now_playing")
                info["up_next_title"] = lv.get("up_next_title") or ""
        except Exception as exc:
            info["error"] = str(exc)
        live_cache["ts"] = now
        live_cache["data"] = info
        return info

    def _get_storage_stats() -> dict[str, Any]:
        # Never block a status poll on a recursive NAS directory walk.
        def refresh() -> None:
            try:
                storage_cache["data"] = _measure_storage()
            except OSError:
                log.exception("Measuring episode storage failed")
                storage_cache["data"] = {"unavailable": True, "library_dir": str(cfg.library_dir or "")}
            finally:
                storage_cache["ts"] = time.time()
                storage_lock.release()

        if time.time() - storage_cache["ts"] >= 120 and storage_lock.acquire(blocking=False):
            Thread(target=refresh, name="studio-storage", daemon=True).start()
        return storage_cache["data"]

    def _measure_storage() -> dict[str, Any]:
        storage_root = cfg.library_dir or cfg.data_dir
        if cfg.library_dir and not cfg.library_dir.is_dir():
            return {"library_dir": str(cfg.library_dir), "unavailable": True}
        du = shutil.disk_usage(storage_root)
        root = cfg.library_dir or cfg.episodes_dir
        ep_bytes = 0
        for ep in store.list_ready_episodes_chronological():
            try:
                ep_bytes += (root / ep.episode_id / "episode.mp4").stat().st_size
            except FileNotFoundError:
                continue
        data = {
            "episodes_bytes": ep_bytes,
            "workspace_bytes": _dir_size_bytes(root),
            "library_dir": str(cfg.library_dir or ""),
            "disk_total_bytes": du.total,
            "disk_used_bytes": du.used,
            "disk_free_bytes": du.free,
            "data_dir": str(cfg.data_dir),
        }
        return data

    @app.get("/music", response_class=HTMLResponse)
    @app.get("/", response_class=HTMLResponse)
    def studio_index() -> HTMLResponse:
        html_path = Path(__file__).with_name("studio.html")
        if not html_path.is_file():
            return HTMLResponse("<h1>Infinite Pawn Studio</h1><p>studio.html missing.</p>", status_code=500)
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/studio/music")
    def api_studio_music() -> list[dict[str, Any]]:
        recent = {}
        for row in store.background_credits():
            for half, key in (("First half", "first_cue"), ("Second half", "second_cue")):
                recent.setdefault(row[key], f"{row['title']} · {half}")
        tracks = []
        for cue, path in _music_files(cfg.audio_fx_dir).items():
            try:
                with wave.open(str(path), "rb") as wav:
                    seconds = round(wav.getnframes() / wav.getframerate())
            except (OSError, EOFError, wave.Error, ZeroDivisionError):
                seconds = None  # A browser can still play some unsupported WAV encodings.
            tracks.append({"cue": cue, "seconds": seconds, "recent": recent.get(cue),
                           "preview": path.parent == cfg.audio_fx_dir / "previews",
                           "retired": path.parent == cfg.audio_fx_dir / "retired"})
        return tracks

    @app.get("/api/studio/music/{cue}")
    def studio_music_audio(cue: str) -> FileResponse:
        path = _music_files(cfg.audio_fx_dir).get(cue)
        if path is None:
            raise HTTPException(status_code=404, detail="Background track not found")
        return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "private, no-cache"})

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"ok": True, "service": "infinite-pawn-studio"}

    if jobs is not None:
        @app.post("/api/studio/batches", status_code=202)
        def enqueue(body: BatchRequest) -> dict[str, str]:
            try:
                jobs.enqueue(str(body.request_id), body.count)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"id": str(body.request_id)}

        @app.post("/api/studio/batches/{batch_id}/retry", status_code=202)
        def retry(batch_id: UUID) -> dict[str, bool]:
            if not jobs.retry(str(batch_id)):
                raise HTTPException(status_code=409, detail="Only a failed batch can be retried")
            return {"queued": True}

        @app.post("/api/studio/batches/{batch_id}/episodes/{episode_id}/retry", status_code=202)
        def retry_episode(batch_id: UUID, episode_id: str) -> dict[str, bool]:
            if not jobs.retry_episode(str(batch_id), episode_id):
                raise HTTPException(status_code=409, detail="Only a failed episode in this batch can be retried")
            return {"queued": True}

    @app.get("/api/studio/overview")
    def api_studio_overview() -> dict[str, Any]:
        counts, batches = jobs.overview() if jobs is not None else (store.count_by_status(), None)
        procs = producer_processes()
        if not batches or not any(b["status"] == "running" for b in batches):
            procs = [p for p in procs if p["command"] != "studio-work"]
        log_path = cfg.data_dir / "batch.log"
        log_lines = _read_log_tail(log_path, max_lines=450)
        sec_per_frame = _frame_rate(log_lines, cfg.video_mode)
        cast_rate = None
        if cast_refinement_enabled(cfg) and sec_per_frame:
            # The six extra steps measured 101 s for 124 frames and 128 s for 158.
            # Replace this initial estimate with wall times from refined shots only.
            cast_rate = _frame_rate(log_lines, cfg.video_mode, refined=True) or sec_per_frame + 0.81

        def shot_seconds(script_json: str) -> dict[int, float]:
            if not sec_per_frame:
                return {}
            return {
                idx: frames * (cast_rate if cast_rate and speaker in bible["cast"] else sec_per_frame)
                for idx, frames, speaker in _shot_frames(script_json)
            }

        timings = _read_timings(cfg.data_dir / "render_timings.jsonl", cfg.episodes_dir)
        rendering_eps = store.list_episodes(status="rendering", limit=3)
        # New scripts can finish while a shot is on the GPU. Keep the render clock
        # and active episode tied to the renderer when their log entries interleave.
        recent_log = log_lines[-60:]
        if rendering_eps:
            recent_log = [line for line in recent_log if "Writing scripts with OpenAI" not in line
                          and not SCRIPTED_RE.search(line)]
        activity = _parse_active_activity(recent_log, running=bool(procs))
        active_ep = None
        if rendering_eps:
            rec = next((ep for ep in rendering_eps if ep.episode_id == activity["episode_id"]), rendering_eps[0])
            ep_dir = cfg.episodes_dir / rec.episode_id
            kfs_done = len(list((ep_dir / "keyframes").glob("shot_*.png"))) if (ep_dir / "keyframes").is_dir() else 0
            script_shots = 0
            try:
                script_shots = len(json.loads(rec.script_json).get("shots") or [])
            except Exception:
                pass
            active_ep = {
                "episode_id": rec.episode_id,
                "title": rec.title,
                "item_name": rec.item_name,
                "asking_price": rec.asking_price,
                "shots_total": script_shots,
                "keyframes_done": kfs_done,
                **_episode_clock(ep_dir, script_shots, timings, shot_seconds(rec.script_json)),
            }

        try:
            spark = spark_mode.status() if spark_mode.configured else {"configured": False, "mode": "unconfigured"}
        except Exception as exc:
            spark = {"configured": True, "mode": "unreachable", "error": str(exc)}

        recent_totals = [float(t["total_sec"]) for t in timings if t.get("total_sec") and not t.get("rebuild")][:5]
        latest_sec = recent_totals[0] if recent_totals else 0.0
        avg_sec = (sum(recent_totals) / len(recent_totals)) if recent_totals else 0.0
        eta_per_ep_sec = median(recent_totals[:3]) if recent_totals else 2040.0
        to_write = sum(b["unwritten"] for b in (batches or []) if b["status"] in ("queued", "running"))
        queued_total = to_write + counts.get("scripted", 0) + counts.get("rendering", 0)

        queue_sec = queued_total * eta_per_ep_sec
        if sec_per_frame:
            def timing_median(key: str) -> float:
                values = [t[key] for t in timings if not t.get("rebuild") and t.get(key)][:5]
                return median(values) if values else 0.0

            first_clip, compose = timing_median("first_clip_sec"), timing_median("compose_sec")
            queue_sec = to_write * eta_per_ep_sec
            for episode in store.list_episodes(status="scripted", limit=-1):
                estimates = list(shot_seconds(episode.script_json).values())
                queue_sec += (max(first_clip, estimates[0]) + sum(estimates[1:]) + compose
                              if estimates else eta_per_ep_sec)
            if active_ep:
                finish = active_ep["estimated_finish_at"]
                queue_sec += max(0, finish - time.time()) if finish else eta_per_ep_sec
        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "show_title": bible["show"]["title"],
            "batches": batches,
            "producer": {
                "running": bool(procs),
                "processes": procs,
                "activity": activity,
                "active_episode": active_ep,
            },
            "spark": spark,
            "counts": {
                "to_write": to_write if batches is not None else None,
                "in_production": queued_total + counts.get("archiving", 0),
                "archiving": counts.get("archiving", 0),
                "ready": int(counts.get("ready", 0)),
                "scripted": int(counts.get("scripted", 0)),
                "rendering": int(counts.get("rendering", 0)),
                "failed": int(counts.get("failed", 0)),
            },
            "timings": {
                "rows": timings[:25],
                "seconds_per_frame": sec_per_frame,
                "refined_seconds_per_frame": cast_rate,
                "latest_min": round(latest_sec / 60.0, 1) if latest_sec else None,
                "avg_recent_min": round(avg_sec / 60.0, 1) if avg_sec else None,
                "est_queue_hours": round(queue_sec / 3600.0, 1) if queued_total else 0.0,
            },
            "broadcast_live": _get_public_broadcast() if public_url else None,
            "ready_runtime_sec": store.ready_runtime_sec(),
            "storage": _get_storage_stats(),
            "config": {
                "episode_length": cfg.episode_length,
                "video_mode": cfg.video_mode,
                "cast_audio_refine": cast_refinement_enabled(cfg),
                "resolution": f"{cfg.video_width}x{cfg.video_height}",
                "video_lora": Path(cfg.video_lora.split(":")[0]).name if cfg.video_lora else "none",
                "lora_trigger": cfg.lora_trigger,
                "coolify_auto_sync": cfg.coolify_auto_sync,
            },
            "log_tail": log_lines[-45:],
        }

    @app.get("/api/studio/episodes")
    def api_studio_episodes(status: str | None = None, limit: int = 200, offset: int = 0,
                            search: str = "") -> dict[str, Any]:
        limit = min(500, max(1, limit))
        offset = max(0, offset)
        eps = store.list_episodes(status=status or None, limit=limit + 1, offset=offset, search=search)
        out = []
        failed = jobs.failed_members() if jobs and any(e.status == "failed" for e in eps[:limit]) else {}
        publications = store.publication_status() if any(e.status == "ready" for e in eps[:limit]) else {}
        for e in eps[:limit]:
            ep_dir = cfg.episodes_dir / e.episode_id
            mp4 = Path(e.video_path) if e.video_path else (ep_dir / "episode.mp4")
            mp4_bytes = mp4.stat().st_size if mp4.is_file() else 0
            thumb = Path(e.thumbnail_path) if e.thumbnail_path else (ep_dir / "thumbnail.jpg")
            has_thumb = thumb.is_file() or (ep_dir / "refs" / "item.png").is_file()
            long_lines = []
            shots_count = 0
            archetype = ""
            deal_type = "sale"
            try:
                sdata = json.loads(e.script_json)
                if cfg.video_mode.startswith("ref2va"):
                    long_lines = [sh["index"] for sh in sdata.get("shots", []) if len(sh["dialogue"].split()) > 30]
                shots_count = len(sdata.get("shots") or [])
                archetype = str(sdata.get("archetype") or "")
                deal_type = sdata.get("deal_type", "sale")
            except Exception:
                pass
            out.append(
                {
                    "episode_id": e.episode_id,
                    "title": e.title,
                    "item_name": e.item_name,
                    "asking_price": e.asking_price,
                    "appraised_value": e.appraised_value,
                    "final_offer": e.final_offer,
                    "deal_closed": e.deal_closed,
                    "status": e.status,
                    "duration_sec": round(e.duration_sec or 0.0, 2),
                    "shots": shots_count,
                    "long_lines": long_lines,
                    "publication": publications.get(e.episode_id),
                    "archetype": archetype,
                    "deal_type": deal_type,
                    "mp4_bytes": mp4_bytes,
                    "has_video": mp4.is_file(),
                    "has_thumb": has_thumb,
                    "error": e.error,
                    "retry": failed.get(e.episode_id),
                    "created_at": e.created_at,
                    "rendered_at": e.rendered_at,
                }
            )
        return {"episodes": out, "has_more": len(eps) > limit}

    @app.get("/api/studio/episodes/{episode_id}")
    def api_studio_episode_detail(episode_id: str) -> dict[str, Any]:
        ep = store.get_episode(episode_id)
        if not ep or ep.status == "retired":
            raise HTTPException(status_code=404, detail="Episode not found")
        ep_dir = cfg.episodes_dir / ep.episode_id
        clips = []
        for clip in sorted((ep_dir / "clips").glob("shot_*.mp4")):
            try:
                saved = clip.stat().st_mtime
            except FileNotFoundError:
                continue
            clips.append({"name": clip.stem, "saved_at": datetime.fromtimestamp(saved, timezone.utc).isoformat()})
        kfs = sorted(p.name for p in (ep_dir / "keyframes").glob("shot_*.png")) if (ep_dir / "keyframes").is_dir() else []
        mp4 = Path(ep.video_path) if ep.video_path else (ep_dir / "episode.mp4")
        music = store.background_credits(episode_id)
        return {
            "episode_id": ep.episode_id,
            "music": [music[0]["first_cue"], music[0]["second_cue"]] if music else [],
            "status": ep.status,
            "duration_sec": ep.duration_sec,
            "error": ep.error,
            "has_video": mp4.is_file(),
            "rendered_at": ep.rendered_at,
            "clips": clips,
            "clips_rendered": len(clips),
            "keyframes_rendered": len(kfs),
            "script": json.loads(ep.script_json),
            "ref2va": cfg.video_mode.startswith("ref2va"),
        }

    @app.get("/api/studio/episodes/{episode_id}/video")
    def api_studio_episode_video(episode_id: str) -> FileResponse:
        ep = store.get_episode(episode_id)
        if not ep or ep.status == "retired":
            raise HTTPException(status_code=404, detail="Episode not found")
        mp4 = Path(ep.video_path) if ep.video_path and Path(ep.video_path).is_file() else (cfg.episodes_dir / ep.episode_id / "episode.mp4")
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail="Video not rendered yet")
        return FileResponse(str(mp4), media_type="video/mp4")

    @app.get("/api/studio/episodes/{episode_id}/thumb")
    def api_studio_episode_thumb(episode_id: str) -> FileResponse:
        ep = store.get_episode(episode_id)
        if not ep or ep.status == "retired":
            raise HTTPException(status_code=404, detail="Episode not found")
        ep_dir = cfg.episodes_dir / ep.episode_id
        for cand, mime in (
            (Path(ep.thumbnail_path) if ep.thumbnail_path else ep_dir / "thumbnail.jpg", "image/jpeg"),
            (ep_dir / "thumbnail.jpg", "image/jpeg"),
            (ep_dir / "refs" / "item.png", "image/png"),
        ):
            if cand.is_file():
                return FileResponse(str(cand), media_type=mime)
        raise HTTPException(status_code=404, detail="No thumbnail available")

    return app
