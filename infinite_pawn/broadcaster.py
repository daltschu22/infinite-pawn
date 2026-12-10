"""Backend-managed 24/7 live HLS broadcast engine (RFC 8216 sliding-window stream).

Every ready episode is pre-segmented once into uniform 4-second H.264/AAC MPEG-TS
segments with forced 2-second IDR keyframes so transitions across episodes are
seamless and steady-state streaming uses near-zero CPU. Viewers tune into a single
continuous `/live/stream.m3u8` feed controlled exclusively by the backend; individual
episode files are never exposed to browsers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any

from .config import Settings
from .db import Store
from .models import EpisodeRecord
from .media_library import write_metadata


log = logging.getLogger(__name__)
EXTINF_RE = re.compile(r"#EXTINF:([0-9.]+),")


@dataclass(frozen=True)
class LiveSegment:
    seq: int
    episode_id: str
    title: str
    item_name: str
    asking_price: int
    appraised_value: int
    final_offer: int
    deal_closed: bool
    path: Path
    duration: float
    start_at: float
    end_at: float
    discontinuity: bool = False


def get_cached_hls_segments(mp4_path: Path, hls_dir: Path) -> list[tuple[Path, float]] | None:
    """Return cached HLS segments if manifest matches mp4 mtime/size and all .ts files exist."""
    try:
        stat = mp4_path.stat()
    except OSError:
        return None
    generation = hls_dir / f"{stat.st_mtime_ns}-{stat.st_size}"
    if generation.is_dir():
        hls_dir = generation
    manifest_path = hls_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            if meta.get("mtime_ns") == stat.st_mtime_ns and meta.get("size") == stat.st_size:
                segs = [(hls_dir / item["file"], float(item["duration"])) for item in meta.get("segments", [])]
                if segs and all(math.isfinite(d) and d > 0 and p.stat().st_size >= 188 for p, d in segs):
                    return segs
        except (OSError, ValueError, KeyError):
            pass
    return None


def ensure_hls_segments(mp4_path: Path, hls_dir: Path, *, segment_sec: int = 4) -> list[tuple[Path, float]]:
    """Pre-segment one broadcast MP4 into uniform 4s MPEG-TS HLS segments (cached on disk)."""
    cached = get_cached_hls_segments(mp4_path, hls_dir)
    if cached is not None:
        return cached
    stat = mp4_path.stat()

    hls_dir.mkdir(parents=True, exist_ok=True)
    generation = hls_dir / f"{stat.st_mtime_ns}-{stat.st_size}"
    tmp_dir = Path(tempfile.mkdtemp(dir=hls_dir, prefix=".encoding-"))
    index_m3u8 = tmp_dir / "index.m3u8"
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=codec_name,profile,channels,sample_rate", "-of", "json", str(mp4_path)],
            capture_output=True, text=True, check=True,
        )
        tracks = json.loads(probe.stdout).get("streams", [])
        track = tracks[0] if tracks else {}
        compatible = (track.get("codec_name") == "aac" and track.get("profile") == "LC"
                      and track.get("channels") == 2 and track.get("sample_rate") == "44100")
        audio_args = ["-c:a", "copy"] if compatible else ["-c:a", "aac", "-b:a", "256k", "-ar", "44100", "-ac", "2"]
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(mp4_path),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "24",
                "-g",
                "48",
                "-keyint_min",
                "48",
                "-sc_threshold",
                "0",
                *audio_args,
                "-f",
                "hls",
                "-hls_time",
                str(segment_sec),
                "-hls_list_size",
                "0",
                "-hls_playlist_type",
                "vod",
                "-hls_flags",
                "independent_segments",
                "-hls_segment_filename",
                str(tmp_dir / "seg_%04d.ts"),
                str(index_m3u8),
            ],
            check=True,
        )
        lines = index_m3u8.read_text(encoding="utf-8").splitlines()
        parsed: list[dict[str, Any]] = []
        pending_dur: float | None = None
        for ln in lines:
            ln = ln.strip()
            m = EXTINF_RE.match(ln)
            if m:
                pending_dur = float(m.group(1))
            elif pending_dur is not None and ln and not ln.startswith("#"):
                parsed.append({"file": ln, "duration": round(pending_dur, 6)})
                pending_dur = None
        if not parsed:
            raise RuntimeError(f"FFmpeg produced zero HLS segments for {mp4_path}")

        (tmp_dir / "manifest.json").write_text(
            json.dumps({"mtime_ns": stat.st_mtime_ns, "size": stat.st_size, "segments": parsed}, indent=2),
            encoding="utf-8",
        )
        if mp4_path.stat().st_mtime_ns != stat.st_mtime_ns:
            raise RuntimeError("Episode changed during HLS preparation")
        if generation.is_dir() and not get_cached_hls_segments(mp4_path, hls_dir):
            # Keep damaged material out of the active cache while installing a verified replacement.
            with tempfile.TemporaryDirectory(dir=hls_dir, prefix=".repair-") as staging:
                generation.rename(Path(staging) / "damaged")
                try:
                    tmp_dir.rename(generation)
                except OSError:
                    (Path(staging) / "damaged").rename(generation)
                    raise
        try:
            if tmp_dir.exists():
                tmp_dir.rename(generation)
        except OSError:
            concurrent = get_cached_hls_segments(mp4_path, hls_dir)
            if concurrent:
                return concurrent
            raise
        log.info("Pre-segmented HLS for %s: %d segments", mp4_path.parent.name, len(parsed))
        return [(generation / item["file"], float(item["duration"])) for item in parsed]
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class LiveBroadcastChannel:
    """Authoritative backend 24/7 live HLS channel scheduler."""

    def __init__(
        self,
        settings: Settings,
        store: Store,
        *,
        window_size: int = 6,
        grace_segments: int = 4,
    ):
        self.settings = settings
        self.store = store
        self.window_size = max(3, window_size)
        self.grace_segments = max(2, grace_segments)
        self._lock = threading.Lock()
        self._timeline: deque[LiveSegment] = deque()
        self._next_seq: int = time.time_ns() // 1_000_000
        self._discontinuity_seq: int = 0
        self._last_episode_id: str = ""
        self._up_next_title: str = ""
        self._has_emitted_any: bool = False
        self._segmenting: set[str] = set()
        self._seg_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ticker_thread: threading.Thread | None = None

        self._last_tick_seq = 0
        self._last_advance = 0.0
        self._checkpoint = settings.data_dir / "broadcast-state.json"
        try:
            state = json.loads(self._checkpoint.read_text())
            timeline = deque(LiveSegment(**dict(row, path=Path(row["path"]))) for row in state["segments"])
            if timeline:
                self._next_seq = timeline[-1].seq + 1
                self._last_episode_id = timeline[-1].episode_id
                self._up_next_title = state.get("up_next", "")
                self._discontinuity_seq = int(state["discontinuities"])
                self._has_emitted_any = True
                self._timeline = timeline
        except FileNotFoundError:
            pass
        except (ValueError, TypeError, KeyError, OSError):
            log.exception("Could not restore broadcast checkpoint")

    def _save_clock(self) -> None:
        write_metadata(self._checkpoint, {"discontinuities": self._discontinuity_seq, "up_next": self._up_next_title,
            "segments": [dict(asdict(seg), path=str(seg.path)) for seg in self._timeline]})

    def healthy(self) -> bool:
        with self._lock:
            if not self._last_advance or time.monotonic() - self._last_advance > 20:
                return False
            seg = next((s for s in self._timeline if s.seq == self._last_tick_seq), None)
            try:
                if seg:
                    with seg.path.open("rb") as stream:
                        packet = stream.read(188)
                        return len(packet) == 188 and packet[0] == 0x47
            except OSError:
                pass
            return False

    def _schedule_presegment(self, ep: EpisodeRecord, mp4: Path) -> None:
        hls_dir = self.settings.episodes_dir / ep.episode_id / "hls"
        if get_cached_hls_segments(mp4, hls_dir) is not None:
            return
        with self._seg_lock:
            if self._segmenting:
                return
            self._segmenting.add(ep.episode_id)

        def _worker() -> None:
            try:
                ensure_hls_segments(mp4, hls_dir)
            except Exception:
                log.exception("Background HLS pre-segmentation failed for %s", ep.episode_id)
            finally:
                with self._seg_lock:
                    self._segmenting.discard(ep.episode_id)

        threading.Thread(target=_worker, name=f"hls-seg-{ep.episode_id}", daemon=True).start()

    def start(self) -> None:
        """Start the always-on 24/7 background broadcast ticker (runs continuously regardless of viewers)."""
        if self._ticker_thread is not None and self._ticker_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            log.info("Live 24/7 HLS broadcaster thread started")
            next_scan = 0.0
            while not self._stop_event.is_set():
                try:
                    # Pre-segment any newly synced episodes off-lock before ticking the timeline
                    if time.monotonic() >= next_scan:
                        for ep, mp4 in self._playable_episodes():
                            self._schedule_presegment(ep, mp4)
                        next_scan = time.monotonic() + 10
                    with self._lock:
                        active = self._advance_locked(time.time())
                        if active and active[-1].seq != self._last_tick_seq:
                            if self._last_tick_seq and active[-1].seq > self._last_tick_seq:
                                self._last_advance = time.monotonic()
                            self._last_tick_seq = active[-1].seq
                except Exception:
                    log.exception("Broadcaster tick failed")
                self._stop_event.wait(1.0)

        self._ticker_thread = threading.Thread(target=_loop, name="live-broadcaster", daemon=True)
        self._ticker_thread.start()

    def stop(self) -> None:
        """Signal the background broadcast ticker thread to stop."""
        self._stop_event.set()
        if self._ticker_thread:
            self._ticker_thread.join(timeout=5)

    def _resolve_video(self, ep: EpisodeRecord) -> Path | None:
        if ep.video_path and Path(ep.video_path).is_file():
            return Path(ep.video_path)
        fallback = self.settings.episodes_dir / ep.episode_id / "episode.mp4"
        return fallback if fallback.is_file() else None

    def _playable_episodes(self) -> list[tuple[EpisodeRecord, Path]]:
        ready = self.store.list_ready_episodes_chronological()
        out: list[tuple[EpisodeRecord, Path]] = []
        for ep in ready:
            mp4 = self._resolve_video(ep)
            if mp4 is not None:
                out.append((ep, mp4))
        return out

    def _pick_next_episode(self, playable: list[tuple[EpisodeRecord, Path]]) -> tuple[EpisodeRecord, Path]:
        if len(playable) == 1:
            return playable[0]
        ids = [ep.episode_id for ep, _ in playable]
        if self._last_episode_id in ids:
            idx = (ids.index(self._last_episode_id) + 1) % len(playable)
            return playable[idx]
        return playable[0]

    def _queue_next_episode(self, start_at: float) -> bool:
        playable = self._playable_episodes()
        if not playable:
            self._up_next_title = ""
            return False

        ep, mp4 = self._pick_next_episode(playable)
        hls_dir = self.settings.episodes_dir / ep.episode_id / "hls"
        segs = get_cached_hls_segments(mp4, hls_dir)
        if segs is None:
            # Avoid blocking live HTTP requests on FFmpeg when another episode is already segmented!
            cached_playable: list[tuple[EpisodeRecord, Path, list[tuple[Path, float]]]] = []
            for cand_ep, cand_mp4 in playable:
                cand_segs = get_cached_hls_segments(cand_mp4, self.settings.episodes_dir / cand_ep.episode_id / "hls")
                if cand_segs is not None:
                    cached_playable.append((cand_ep, cand_mp4, cand_segs))
            if cached_playable:
                self._schedule_presegment(ep, mp4)
                # Pick next already-cached episode cleanly
                cached_ids = [e.episode_id for e, _, _ in cached_playable]
                if self._last_episode_id in cached_ids and len(cached_playable) > 1:
                    nxt = (cached_ids.index(self._last_episode_id) + 1) % len(cached_playable)
                    ep, mp4, segs = cached_playable[nxt]
                else:
                    ep, mp4, segs = cached_playable[0]
            else:
                self._schedule_presegment(ep, mp4)
                return False

        # Warm any remaining unsegmented episodes in the background so future transitions are instant
        for cand_ep, cand_mp4 in playable:
            if cand_ep.episode_id != ep.episode_id:
                self._schedule_presegment(cand_ep, cand_mp4)

        cursor = start_at
        for idx, (seg_path, dur) in enumerate(segs):
            self._timeline.append(
                LiveSegment(
                    seq=self._next_seq,
                    episode_id=ep.episode_id,
                    title=ep.title,
                    item_name=ep.item_name,
                    asking_price=ep.asking_price,
                    appraised_value=ep.appraised_value,
                    final_offer=ep.final_offer,
                    deal_closed=ep.deal_closed,
                    path=seg_path,
                    duration=dur,
                    start_at=cursor,
                    end_at=cursor + dur,
                    discontinuity=(idx == 0 and self._has_emitted_any),
                )
            )
            self._next_seq += 1
            cursor += dur

        self._has_emitted_any = True
        self._last_episode_id = ep.episode_id
        # Compute up-next title for metadata banner
        ids = [e.episode_id for e, _ in playable]
        nxt_idx = (ids.index(ep.episode_id) + 1) % len(playable)
        self._up_next_title = playable[nxt_idx][0].title if len(playable) > 1 else ""
        self._save_clock()
        return True

    def _advance_locked(self, now: float) -> list[LiveSegment]:
        """Advance rolling live broadcast window to `now` and return active playlist segments."""
        if self._timeline and self._timeline[-1].end_at < now - 120:
            # Fast-forward whole catalog rotations after downtime, preserving sequence numbers.
            catalog = self._playable_episodes()
            cached = [get_cached_hls_segments(mp4, self.settings.episodes_dir / ep.episode_id / "hls") or []
                      for ep, mp4 in catalog]
            cycle = sum(duration for segments in cached for _, duration in segments)
            if cycle:
                cycles = int((now - self._timeline[-1].end_at) // cycle)
                if cycles:
                    last = self._timeline[-1]
                    offset = cycles * sum(map(len, cached))
                    self._discontinuity_seq += sum(s.discontinuity for s in self._timeline) + cycles * sum(bool(c) for c in cached)
                    self._next_seq += offset
                    self._timeline = deque([replace(last, seq=last.seq + offset, discontinuity=False,
                        start_at=last.start_at + cycles * cycle, end_at=last.end_at + cycles * cycle)])
        if not self._timeline:
            if not self._queue_next_episode(now - 20.0):
                return []

        # Keep at least 24s buffered ahead of `now` so transitions never starve
        while self._timeline and self._timeline[-1].end_at < now + 24.0:
            if not self._queue_next_episode(self._timeline[-1].end_at):
                break

        # Active live segments = segments already published (start_at <= now), capped to window_size
        published = [seg for seg in self._timeline if seg.start_at <= now]
        if not published and self._timeline:
            published = [self._timeline[0]]
        active = published[-self.window_size :]

        # Prune expired segments older than active window + grace buffer, updating discontinuity_sequence
        if active:
            keep_from_seq = active[0].seq - self.grace_segments
            while self._timeline and self._timeline[0].seq < keep_from_seq:
                evicted = self._timeline.popleft()
                if evicted.discontinuity:
                    self._discontinuity_seq += 1

        return active

    def render_m3u8(self, now: float | None = None) -> str | None:
        """Render the live rolling RFC 8216 HLS playlist for the current instant."""
        ts = time.time() if now is None else now
        with self._lock:
            active = self._advance_locked(ts)
            if not active:
                return None

            # Compute discontinuity sequence up through active[0] (inclusive) so epoch stays constant
            # as a discontinuity boundary slides from idx>0 to idx==0 to eviction.
            disc_seq = self._discontinuity_seq
            for seg in self._timeline:
                if seg.seq > active[0].seq:
                    break
                if seg.discontinuity:
                    disc_seq += 1

            target_dur = max(4, math.ceil(max(s.duration for s in active)))
            lines = [
                "#EXTM3U",
                "#EXT-X-VERSION:3",
                "#EXT-X-INDEPENDENT-SEGMENTS",
                f"#EXT-X-TARGETDURATION:{target_dur}",
                f"#EXT-X-MEDIA-SEQUENCE:{active[0].seq}",
                f"#EXT-X-DISCONTINUITY-SEQUENCE:{disc_seq}",
            ]
            for idx, seg in enumerate(active):
                if seg.discontinuity and idx > 0:
                    lines.append("#EXT-X-DISCONTINUITY")
                lines.append(f"#EXTINF:{seg.duration:.6f},")
                lines.append(f"/live/seg/{seg.seq}.ts")
            return "\n".join(lines) + "\n"

    def resolve_segment(self, seq: int, now: float | None = None) -> Path | None:
        """Return segment path ONLY if it is inside the current live rolling window + grace buffer."""
        ts = time.time() if now is None else now
        with self._lock:
            active = self._advance_locked(ts)
            if not active:
                return None
            min_seq = active[0].seq - self.grace_segments
            max_seq = active[-1].seq
            if seq < min_seq or seq > max_seq:
                return None
            for seg in self._timeline:
                if seg.seq == seq and seg.path.is_file():
                    return seg.path
            return None

    def now_playing(self, now: float | None = None) -> dict[str, Any]:
        """Return read-only broadcast metadata synchronized to the viewer playback edge (~8s behind live head)."""
        ts = time.time() if now is None else now
        with self._lock:
            active = self._advance_locked(ts)
            if not active:
                return {"live": False, "stream_url": "", "now_playing": None, "up_next_title": ""}

            # Standard HLS live latency is ~2 segments (~8s) behind live edge
            viewer_ts = ts - 8.0
            chosen = active[-1]
            for seg in active:
                if seg.start_at <= viewer_ts < seg.end_at:
                    chosen = seg
                    break
            else:
                if viewer_ts < active[0].start_at:
                    chosen = active[0]

            # Find up-next title if another episode is queued after `chosen`
            up_next = self._up_next_title
            for seg in self._timeline:
                if seg.seq > chosen.seq and seg.episode_id != chosen.episode_id:
                    up_next = seg.title
                    break

            return {
                "live": True,
                "stream_url": "/live/stream.m3u8",
                "now_playing": {
                    "title": chosen.title,
                    "item_name": chosen.item_name,
                    "asking_price": chosen.asking_price,
                    "appraised_value": chosen.appraised_value,
                    "final_offer": chosen.final_offer,
                    "deal_closed": chosen.deal_closed,
                },
                "up_next_title": up_next if up_next != chosen.title else "",
            }
