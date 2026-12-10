"""Strictly-local Producer Studio & Render Status dashboard (never exposed publicly)."""

from __future__ import annotations

from collections import deque
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .config import Settings, load_show_bible
from .db import Store
from .spark_mode import SparkModeClient


log = logging.getLogger(__name__)

SHOT_RE = re.compile(r"\[(?P<ep>ep_[a-zA-Z0-9]+)\]\s+Rendering video\+audio\s+(?P<idx>\d+)/(?P<total>\d+)\s+\((?P<beat>[^,]+),\s+mode=[^,]+,\s+(?P<frames>\d+)f\):\s*(?P<line>.*)")
KF_RE = re.compile(r"\[(?P<ep>ep_[a-zA-Z0-9]+)\]\s+(?:Composing|Reusing).*?(?P<idx>\d+)/(?P<total>\d+)\s+\((?P<beat>[^)]+)\)")
SCRIPTED_RE = re.compile(r"Scripted\s+\[(?P<ep>ep_[a-zA-Z0-9]+)\]:\s*(?P<desc>.*)")


def _read_log_tail(log_path: Path, max_lines: int = 80) -> list[str]:
    if not log_path.is_file():
        return []
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            return [ln.rstrip("\n") for ln in deque(fh, maxlen=max_lines)]
    except OSError:
        return []


def _find_producer_processes() -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,etime,args"], text=True, timeout=3)
    except Exception:
        return procs
    for raw in out.splitlines()[1:]:
        parts = raw.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, etime, cmd = parts
        match = re.match(
            r"^(?:(?:\S*/)?python[\d.]*\s+(?:-\S+\s+)*(?:infinite_pawn\.cli|(?:\S*/)?infinite-pawn)|"
            r"(?:\S*/)?infinite-pawn)\s+(?:--verbose\s+|-v\s+)?(produce|render|write)\b",
            cmd,
        )
        if match:
            procs.append({"pid": int(pid_s), "elapsed": etime, "command": match.group(1)})
    return procs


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
        if "Switching Spark to LLM mode" in ln or SCRIPTED_RE.search(ln):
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
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _read_timings(path: Path) -> list[dict[str, Any]]:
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
    return list(reversed(rows))


def create_studio_app(settings: Settings | None = None, *, public_url: str = "https://besticandois.com") -> FastAPI:
    cfg = settings or Settings.from_env()
    bible = load_show_bible(cfg.bible_path)
    store = Store(cfg.db_path, read_only=True)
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
    storage_cache: dict[str, Any] = {"ts": 0.0, "data": {}}

    @app.middleware("http")
    async def readonly_and_headers(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "Read-only local status console"}, status_code=405)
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
        now = time.time()
        if now - storage_cache["ts"] < 30.0 and storage_cache["data"]:
            return storage_cache["data"]
        du = shutil.disk_usage(cfg.data_dir)
        ep_bytes = _dir_size_bytes(cfg.episodes_dir)
        data = {
            "episodes_bytes": ep_bytes,
            "disk_total_bytes": du.total,
            "disk_used_bytes": du.used,
            "disk_free_bytes": du.free,
            "data_dir": str(cfg.data_dir),
        }
        storage_cache["ts"] = now
        storage_cache["data"] = data
        return data

    @app.get("/", response_class=HTMLResponse)
    def studio_index() -> HTMLResponse:
        html_path = Path(__file__).with_name("studio.html")
        if not html_path.is_file():
            return HTMLResponse("<h1>Infinite Pawn Studio</h1><p>studio.html missing.</p>", status_code=500)
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        return {"ok": True, "service": "infinite-pawn-studio"}

    @app.get("/api/studio/overview")
    def api_studio_overview() -> dict[str, Any]:
        counts = store.count_by_status()
        procs = _find_producer_processes()
        log_path = cfg.data_dir / "batch.log"
        log_lines = _read_log_tail(log_path, max_lines=60)
        activity = _parse_active_activity(log_lines, running=bool(procs))

        rendering_eps = store.list_episodes(status="rendering", limit=3)
        active_ep = None
        if rendering_eps:
            rec = rendering_eps[0]
            ep_dir = cfg.episodes_dir / rec.episode_id
            clips_done = len(list((ep_dir / "clips").glob("shot_*.mp4"))) if (ep_dir / "clips").is_dir() else 0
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
                "clips_done": clips_done,
                "keyframes_done": kfs_done,
            }

        try:
            spark = spark_mode.status() if spark_mode.configured else {"configured": False, "mode": "unconfigured"}
        except Exception as exc:
            spark = {"configured": True, "mode": "unreachable", "error": str(exc)}

        timings = _read_timings(cfg.data_dir / "render_timings.jsonl")
        recent_totals = [float(t["total_sec"]) for t in timings[:5] if t.get("total_sec")]
        latest_sec = recent_totals[0] if recent_totals else 0.0
        avg_sec = (sum(recent_totals) / len(recent_totals)) if recent_totals else 0.0
        # Use latest warm-ComfyUI timing when available for realistic ETA
        eta_per_ep_sec = latest_sec if latest_sec > 0 else 2040.0
        queued_total = int(counts.get("scripted", 0)) + int(counts.get("rendering", 0))

        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "show_title": bible["show"]["title"],
            "producer": {
                "running": bool(procs),
                "processes": procs,
                "activity": activity,
                "active_episode": active_ep,
            },
            "spark": spark,
            "counts": {
                "ready": int(counts.get("ready", 0)),
                "scripted": int(counts.get("scripted", 0)),
                "rendering": int(counts.get("rendering", 0)),
                "failed": int(counts.get("failed", 0)),
            },
            "timings": {
                "rows": timings[:25],
                "latest_min": round(latest_sec / 60.0, 1) if latest_sec else None,
                "avg_recent_min": round(avg_sec / 60.0, 1) if avg_sec else None,
                "est_queue_hours": round((queued_total * eta_per_ep_sec) / 3600.0, 1) if queued_total else 0.0,
            },
            "broadcast_live": _get_public_broadcast() if public_url else None,
            "ready_runtime_sec": store.ready_runtime_sec(),
            "storage": _get_storage_stats(),
            "config": {
                "episode_length": cfg.episode_length,
                "video_mode": cfg.video_mode,
                "resolution": f"{cfg.video_width}x{cfg.video_height}",
                "video_lora": Path(cfg.video_lora.split(":")[0]).name if cfg.video_lora else "none",
                "lora_trigger": cfg.lora_trigger,
                "coolify_auto_sync": cfg.coolify_auto_sync,
            },
            "log_tail": log_lines[-45:],
        }

    @app.get("/api/studio/episodes")
    def api_studio_episodes(status: str | None = None, limit: int = 200) -> dict[str, Any]:
        eps = store.list_episodes(status=status or None, limit=min(500, max(1, limit)))
        out = []
        for e in eps:
            ep_dir = cfg.episodes_dir / e.episode_id
            mp4 = Path(e.video_path) if e.video_path else (ep_dir / "episode.mp4")
            mp4_bytes = mp4.stat().st_size if mp4.is_file() else 0
            thumb = Path(e.thumbnail_path) if e.thumbnail_path else (ep_dir / "thumbnail.jpg")
            has_thumb = thumb.is_file() or (ep_dir / "refs" / "item.png").is_file()
            shots_count = 0
            archetype = ""
            try:
                sdata = json.loads(e.script_json)
                shots_count = len(sdata.get("shots") or [])
                archetype = str(sdata.get("archetype") or "")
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
                    "archetype": archetype,
                    "mp4_bytes": mp4_bytes,
                    "has_video": mp4.is_file(),
                    "has_thumb": has_thumb,
                    "error": e.error,
                    "created_at": e.created_at,
                    "rendered_at": e.rendered_at,
                }
            )
        return {"episodes": out}

    @app.get("/api/studio/episodes/{episode_id}")
    def api_studio_episode_detail(episode_id: str) -> dict[str, Any]:
        ep = store.get_episode(episode_id)
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        ep_dir = cfg.episodes_dir / ep.episode_id
        clips = sorted(p.name for p in (ep_dir / "clips").glob("shot_*.mp4")) if (ep_dir / "clips").is_dir() else []
        kfs = sorted(p.name for p in (ep_dir / "keyframes").glob("shot_*.png")) if (ep_dir / "keyframes").is_dir() else []
        mp4 = Path(ep.video_path) if ep.video_path else (ep_dir / "episode.mp4")
        return {
            "episode_id": ep.episode_id,
            "status": ep.status,
            "duration_sec": ep.duration_sec,
            "error": ep.error,
            "has_video": mp4.is_file(),
            "clips_rendered": len(clips),
            "keyframes_rendered": len(kfs),
            "script": json.loads(ep.script_json),
        }

    @app.get("/api/studio/episodes/{episode_id}/video")
    def api_studio_episode_video(episode_id: str) -> FileResponse:
        ep = store.get_episode(episode_id)
        if not ep:
            raise HTTPException(status_code=404, detail="Episode not found")
        mp4 = Path(ep.video_path) if ep.video_path and Path(ep.video_path).is_file() else (cfg.episodes_dir / ep.episode_id / "episode.mp4")
        if not mp4.is_file():
            raise HTTPException(status_code=404, detail="Video not rendered yet")
        return FileResponse(str(mp4), media_type="video/mp4")

    @app.get("/api/studio/episodes/{episode_id}/thumb")
    def api_studio_episode_thumb(episode_id: str) -> FileResponse:
        ep = store.get_episode(episode_id)
        if not ep:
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
