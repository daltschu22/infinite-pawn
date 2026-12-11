"""FastAPI 24/7 Web TV server, Viewer Item Submission API, Shop Ledger, and Plex/Tunarr MPEG-TS stream."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import re
import sqlite3
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .audience import PlayerAudience
from .broadcaster import LiveBroadcastChannel
from .config import Settings, load_show_bible
from .db import Store
from .spark_mode import SparkModeClient


log = logging.getLogger(__name__)


class SubmissionRequest(BaseModel):
    item_name: str = Field(..., min_length=3, max_length=120)
    asking_price: int = Field(default=25000, ge=1, le=100_000_000)
    submitted_by: str = Field(default="Walk-In Viewer", max_length=48)
    notes: str = Field(default="", max_length=300)

    @field_validator("item_name", "submitted_by", "notes", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            return " ".join(value.split())
        return value

    @field_validator("submitted_by")
    @classmethod
    def _default_submitter(cls, value: str) -> str:
        return value or "Walk-In Viewer"


class VoteRequest(BaseModel):
    kind: str = Field(..., pattern="^(robbery|fair_deal|call_buddy)$")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.ensure_dirs()
    bible = load_show_bible(cfg.bible_path)
    store = Store(cfg.db_path)
    spark_mode = SparkModeClient(cfg.spark_mode_url)
    broadcaster = LiveBroadcastChannel(cfg, store)
    try:
        audience = PlayerAudience(cfg.data_dir)
    except sqlite3.Error:
        log.exception("Visitor measurement unavailable")
        audience = None

    @asynccontextmanager
    async def lifespan(app):
        broadcaster.start()
        try:
            yield
        finally:
            broadcaster.stop()

    app = FastAPI(
        lifespan=lifespan,
        title="Infinite Pawn TV",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    MAX_WRITE_BODY_BYTES = 16_384

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            if not cfg.enable_legacy_api:
                resp = JSONResponse({"detail": "Method not allowed"}, status_code=405)
                resp.headers["X-Content-Type-Options"] = "nosniff"
                resp.headers["X-Frame-Options"] = "DENY"
                resp.headers["Referrer-Policy"] = "no-referrer"
                return resp
            cl = request.headers.get("content-length")
            if cl is None or not cl.isdigit() or int(cl) > MAX_WRITE_BODY_BYTES:
                return JSONResponse({"detail": "Payload too large"}, status_code=413)
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return response

    if cfg.web_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(cfg.web_dir)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = cfg.web_dir / "index.html"
        if not html_path.is_file():
            return HTMLResponse("<h1>Infinite Pawn</h1><p>Web UI missing.</p>")
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        counts = store.count_by_status()
        return {"ok": True, "ready": counts.get("ready", 0)}

    @app.get("/api/health/broadcast")
    def broadcast_health() -> JSONResponse:
        ok = broadcaster.healthy()
        return JSONResponse({"ok": ok}, status_code=200 if ok else 503, headers={"Cache-Control": "no-store"})

    @app.get("/api/player/presence", status_code=204)
    def player_presence(request: Request) -> Response:
        signal = re.fullmatch(r"([0-9a-f]{5})/(open|playing)", request.headers.get("x-pawn-presence", ""))
        if audience and signal and request.headers.get("sec-fetch-site", "same-origin") == "same-origin":
            try:
                audience.observe(int(signal[1], 16), signal[2] == "playing")
            except sqlite3.Error:
                return Response(status_code=503, headers={"Cache-Control": "no-store"})
        return Response(status_code=204, headers={"Cache-Control": "private, no-store"})

    @app.get("/api/live")
    def api_live() -> JSONResponse:
        """Read-only now-playing metadata synchronized to the live HLS broadcast stream."""
        return JSONResponse(
            broadcaster.now_playing(),
            headers={"Cache-Control": "public, max-age=2, s-maxage=2"},
        )

    @app.get("/live/stream.m3u8")
    def live_stream_m3u8() -> PlainTextResponse:
        """Backend-managed 24/7 live rolling HLS playlist."""
        playlist = broadcaster.render_m3u8()
        if playlist is None:
            raise HTTPException(status_code=503, detail="Broadcast standing by")
        return PlainTextResponse(
            playlist,
            media_type="application/vnd.apple.mpegurl",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/live/seg/{seq}.ts")
    def live_stream_segment(seq: int) -> FileResponse:
        """Serve a single active live-window MPEG-TS segment (edge-cacheable for 30s)."""
        seg_path = broadcaster.resolve_segment(seq)
        if seg_path is None:
            raise HTTPException(status_code=404, detail="Segment expired or unavailable")
        return FileResponse(
            str(seg_path),
            media_type="video/mp2t",
            headers={"Cache-Control": "public, max-age=30, s-maxage=30, immutable"},
        )

    def _resolve_video(ep) -> Path | None:
        if ep.video_path and Path(ep.video_path).is_file():
            return Path(ep.video_path)
        fallback = cfg.episodes_dir / ep.episode_id / "episode.mp4"
        return fallback if fallback.is_file() else None

    def _resolve_thumb(ep) -> Path | None:
        if ep.thumbnail_path and Path(ep.thumbnail_path).is_file():
            return Path(ep.thumbnail_path)
        fallback = cfg.episodes_dir / ep.episode_id / "thumbnail.jpg"
        return fallback if fallback.is_file() else None

    if cfg.enable_legacy_api:
        @app.get("/api/status")
        def api_status() -> dict[str, Any]:
            try:
                mode_info = spark_mode.status()
            except Exception as exc:
                mode_info = {"configured": spark_mode.configured, "mode": "unreachable", "error": str(exc)}
            return {
                "show": bible["show"],
                "counts": store.count_by_status(),
                "video_backend": cfg.video_backend,
                "spark_mode": mode_info,
            }

        @app.get("/api/channel")
        def api_channel() -> dict[str, Any]:
            """Monotonic synchronized continuous cable-TV clock across all viewers."""
            now = time.time()
            cur, offset, nxt, playlist_count = store.advance_channel_state(now)
            rendering = store.list_episodes(status="rendering", limit=3)
            scripted = store.list_episodes(status="scripted", limit=10)

            if cur is None or nxt is None:
                return {
                    "live": False,
                    "now_playing": None,
                    "offset_sec": 0.0,
                    "up_next": None,
                    "playlist_count": 0,
                    "now_rendering": [
                        {"episode_id": e.episode_id, "title": e.title, "item_name": e.item_name} for e in rendering
                    ],
                    "queued_scripts": [
                        {
                            "episode_id": e.episode_id,
                            "title": e.title,
                            "item_name": e.item_name,
                            "asking_price": e.asking_price,
                            "submitted_by": e.submitted_by,
                        }
                        for e in scripted
                    ],
                }

            def _ep_summary(ep) -> dict[str, Any]:
                return {
                    "episode_id": ep.episode_id,
                    "title": ep.title,
                    "item_name": ep.item_name,
                    "asking_price": ep.asking_price,
                    "appraised_value": ep.appraised_value,
                    "final_offer": ep.final_offer,
                    "deal_closed": ep.deal_closed,
                    "duration_sec": ep.duration_sec,
                    "submitted_by": ep.submitted_by,
                    "votes": store.get_votes(ep.episode_id),
                    "video_url": f"/api/episodes/{ep.episode_id}/video",
                    "thumb_url": f"/api/episodes/{ep.episode_id}/thumb",
                }

            return {
                "live": True,
                "server_time": now,
                "now_playing": _ep_summary(cur),
                "offset_sec": round(offset, 2),
                "up_next": _ep_summary(nxt),
                "playlist_count": playlist_count,
                "now_rendering": [
                    {"episode_id": e.episode_id, "title": e.title, "item_name": e.item_name} for e in rendering
                ],
                "queued_scripts": [
                    {
                        "episode_id": e.episode_id,
                        "title": e.title,
                        "item_name": e.item_name,
                        "asking_price": e.asking_price,
                        "submitted_by": e.submitted_by,
                    }
                    for e in scripted
                ],
            }

        @app.get("/api/episodes")
        def api_episodes(status: str | None = None, limit: int = 50) -> dict[str, Any]:
            eps = store.list_episodes(status=status, limit=min(200, max(1, limit)))
            return {
                "episodes": [
                    {
                        "episode_id": e.episode_id,
                        "title": e.title,
                        "item_name": e.item_name,
                        "asking_price": e.asking_price,
                        "appraised_value": e.appraised_value,
                        "final_offer": e.final_offer,
                        "deal_closed": e.deal_closed,
                        "status": e.status,
                        "duration_sec": e.duration_sec,
                        "submitted_by": e.submitted_by,
                        "created_at": e.created_at,
                        "rendered_at": e.rendered_at,
                        "video_url": f"/api/episodes/{e.episode_id}/video" if e.status == "ready" else "",
                        "thumb_url": f"/api/episodes/{e.episode_id}/thumb" if e.thumbnail_path else "",
                    }
                    for e in eps
                ]
            }

        @app.get("/api/episodes/{episode_id}")
        def api_episode_detail(episode_id: str) -> dict[str, Any]:
            ep = store.get_episode(episode_id)
            if not ep:
                raise HTTPException(status_code=404, detail="Episode not found")
            return {
                "episode_id": ep.episode_id,
                "status": ep.status,
                "duration_sec": ep.duration_sec,
                "error": ep.error,
                "votes": store.get_votes(ep.episode_id),
                "video_url": f"/api/episodes/{ep.episode_id}/video" if ep.status == "ready" else "",
                "thumb_url": f"/api/episodes/{ep.episode_id}/thumb" if ep.thumbnail_path else "",
                "script": json.loads(ep.script_json),
            }

        @app.post("/api/episodes/{episode_id}/vote")
        def api_episode_vote(episode_id: str, req: VoteRequest) -> dict[str, Any]:
            ep = store.get_episode(episode_id)
            if not ep:
                raise HTTPException(status_code=404, detail="Episode not found")
            return {"ok": True, "episode_id": episode_id, "votes": store.add_vote(episode_id, req.kind)}

        @app.get("/api/episodes/{episode_id}/thumb")
        def api_episode_thumb(episode_id: str) -> FileResponse:
            ep = store.get_episode(episode_id)
            tpath = _resolve_thumb(ep) if ep else None
            if not tpath:
                raise HTTPException(status_code=404, detail="Episode thumbnail not available")
            return FileResponse(str(tpath), media_type="image/jpeg")

        @app.get("/api/ledger")
        def api_ledger() -> dict[str, Any]:
            return store.shop_ledger()

        @app.get("/api/submissions")
        def api_submissions() -> dict[str, Any]:
            subs = store.list_submissions(limit=30)
            return {"submissions": [s.__dict__ for s in subs]}

        if cfg.enable_submissions:
            @app.post("/api/submit")
            def api_submit(req: SubmissionRequest) -> dict[str, Any]:
                sub = store.add_submission(
                    item_name=req.item_name,
                    asking_price=req.asking_price,
                    submitted_by=req.submitted_by,
                    notes=req.notes,
                )
                return {"ok": True, "submission": sub.__dict__}

    if cfg.enable_vod:
        @app.get("/api/episodes/{episode_id}/video")
        def api_episode_video(episode_id: str) -> FileResponse:
            ep = store.get_episode(episode_id)
            vpath = _resolve_video(ep) if ep else None
            if not vpath:
                raise HTTPException(status_code=404, detail="Episode video not available")
            return FileResponse(str(vpath), media_type="video/mp4")

    if cfg.enable_iptv:
        @app.get("/playlist.m3u", response_class=PlainTextResponse)
        def playlist_m3u(request: Request) -> PlainTextResponse:
            """M3U playlist of all rendered episodes (opt-in via PAWN_ENABLE_IPTV=true)."""
            base = str(request.base_url).rstrip("/")
            ready = store.list_ready_episodes_chronological()
            lines = ["#EXTM3U"]
            for ep in ready:
                lines.append(f"#EXTINF:{int(round(ep.duration_sec or 40))},{ep.title} - {ep.item_name}")
                lines.append(f"{base}/api/episodes/{ep.episode_id}/video")
            return PlainTextResponse("\n".join(lines) + "\n", media_type="audio/x-mpegurl")

        @app.get("/stream.ts")
        def stream_mpegts() -> StreamingResponse:
            """Continuous live MPEG-TS loop (opt-in via PAWN_ENABLE_IPTV=true)."""
            initial = [(e, p) for e in store.list_ready_episodes_chronological() if (p := _resolve_video(e)) is not None]
            if not initial:
                raise HTTPException(status_code=503, detail="No rendered episodes available yet")

            def _generate():
                last_id: str | None = None
                ts_offset = 0.0
                proc: subprocess.Popen | None = None
                try:
                    while True:
                        catalog = [(e, p) for e in store.list_ready_episodes_chronological() if (p := _resolve_video(e)) is not None]
                        if not catalog:
                            break
                        if last_id is None:
                            next_ep, next_path = catalog[0]
                        else:
                            ids = [e.episode_id for e, _ in catalog]
                            if last_id in ids:
                                next_ep, next_path = catalog[(ids.index(last_id) + 1) % len(catalog)]
                            else:
                                next_ep, next_path = catalog[0]
                        last_id = next_ep.episode_id

                        proc = subprocess.Popen(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-re",
                                "-i",
                                str(next_path.resolve()),
                                "-c:v",
                                "libx264",
                                "-preset",
                                "veryfast",
                                "-b:v",
                                "2500k",
                                "-maxrate",
                                "2800k",
                                "-bufsize",
                                "5000k",
                                "-pix_fmt",
                                "yuv420p",
                                "-g",
                                "48",
                                "-c:a",
                                "aac",
                                "-ar",
                                "44100",
                                "-ac",
                                "2",
                                "-b:a",
                                "192k",
                                "-output_ts_offset",
                                f"{ts_offset:.3f}",
                                "-mpegts_flags",
                                "+initial_discontinuity",
                                "-f",
                                "mpegts",
                                "pipe:1",
                            ],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                        )
                        assert proc.stdout is not None
                        while True:
                            chunk = proc.stdout.read(65536)
                            if not chunk:
                                break
                            yield chunk
                        proc.wait(timeout=5)
                        proc = None
                        ts_offset += max(1.0, next_ep.duration_sec or 35.0)
                finally:
                    if proc is not None and proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except subprocess.TimeoutExpired:
                            proc.kill()

            return StreamingResponse(_generate(), media_type="video/mp2t")

    return app
