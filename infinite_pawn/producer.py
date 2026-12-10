"""Continuous 24/7 producer loop that writes scripts and renders episodes while respecting Spark GPU modes."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
import time
from typing import Any

from .backends import create_backend
from .compositor import EpisodeCompositor
from .config import Settings
from .db import Store
from .media_library import archive_episode, render_workspace
from .models import EpisodeScript
from .render_timing import clip_save_times, mark_render_start, shot_pace
from .renderer import EpisodeRenderer
from .spark_mode import SparkModeClient
from .writer import EpisodeWriter


log = logging.getLogger(__name__)


class EndlessProducer:
    """Orchestrates endless Pawn Stars generation with graceful Spark GPU mode cooperation."""

    def __init__(self, settings: Settings, bible: dict[str, Any], store: Store):
        self.settings = settings
        self.bible = bible
        self.store = store
        self.writer = EpisodeWriter(settings, bible)
        self.backend = create_backend(settings)
        self.spark_mode = SparkModeClient(settings.spark_mode_url)
        self.renderer = EpisodeRenderer(settings, bible, self.backend, spark_mode=self.spark_mode)
        self.compositor = EpisodeCompositor(settings, bible, store=store)

    def write_batch(
        self,
        count: int = 3,
        *,
        allow_fallback: bool = True,
        priority_submission_id: int | None = None,
        studio_batch_id: str | None = None,
    ) -> list[EpisodeScript]:
        """Write `count` new episodes, prioritizing `priority_submission_id` or oldest pending viewer submission."""
        if self.spark_mode.configured and self.settings.spark_auto_switch:
            log.info("Switching Spark to LLM mode (%s) for script batching", self.settings.spark_llm_mode)
            self.spark_mode.switch_to(self.settings.spark_llm_mode)

        written: list[EpisodeScript] = []
        pending_priority = priority_submission_id
        for _ in range(count):
            started = time.monotonic()
            recent = self.store.recent_item_names(limit=150)
            ledger = [row["item_name"] for row in self.store.shop_ledger()["inventory"][:10]]
            sub = None
            if pending_priority is not None:
                cand = self.store.get_submission(pending_priority)
                if cand and cand.status == "pending":
                    sub = cand
                pending_priority = None
            if sub is None:
                sub = self.store.next_pending_submission()
            if sub:
                log.info("Writing viewer-submitted deal #%d: %s ($%d)", sub.id, sub.item_name, sub.asking_price)
                script = self.writer.write_episode(
                    recent_items=recent,
                    ledger_items=ledger,
                    requested_item=sub.item_name,
                    requested_price=sub.asking_price,
                    submitted_by=sub.submitted_by,
                    notes=sub.notes,
                    allow_fallback=allow_fallback,
                )
                self.store.save_script(script, studio_batch_id=studio_batch_id)
                self.store.mark_submission_scripted(sub.id, script.episode_id)
            else:
                script = self.writer.write_episode(
                    recent_items=recent,
                    ledger_items=ledger,
                    allow_fallback=allow_fallback,
                )
                self.store.save_script(script, studio_batch_id=studio_batch_id)
            log.info("Scripted [%s]: %s (ask $%s -> offer $%s, closed=%s)", script.episode_id, script.item_name, f"{script.asking_price:,}", f"{script.final_offer:,}", script.deal_closed)
            log.info("[%s] Script saved in %.1fs", script.episode_id, time.monotonic() - started)
            written.append(script)
        return written

    def render_episode(self, episode_id: str, *, skip_existing: bool = True) -> tuple[str, float]:
        """Render and compose one scripted episode into a broadcast MP4."""
        rec = self.store.get_episode(episode_id)
        if not rec:
            raise ValueError(f"Episode not found: {episode_id}")
        script = EpisodeScript.from_dict(json.loads(rec.script_json))

        if self.spark_mode.configured:
            if self.settings.spark_auto_switch:
                log.info("Switching Spark to video mode (%s)", self.settings.spark_video_mode)
                self.spark_mode.switch_to(self.settings.spark_video_mode)
            elif not self.spark_mode.is_ready(self.settings.spark_video_mode):
                raise RuntimeError(
                    f"Spark is currently in mode '{self.spark_mode.current_mode()}', "
                    f"not '{self.settings.spark_video_mode}' (set PAWN_SPARK_AUTO_SWITCH=true to switch automatically)"
                )

        active = self.settings.episodes_dir / episode_id
        published = active.is_symlink() or bool(rec.video_path and (active / "episode.mp4").is_file())
        if active.is_symlink() and not (active / "episode.mp4").is_file():
            raise RuntimeError(f"Published episode is unavailable at {active}")
        if not published:
            self.store.set_episode_status(episode_id, "rendering")
        try:
            with render_workspace(active, published=published, reuse=skip_existing) as work:
                started = time.time() if published else mark_render_start(work)
                ep_dir, clips = self.renderer.render_episode_assets(script, skip_existing=skip_existing, episode_dir=work)
                render_sec = max(0.0, time.time() - started)
                t_after_render = time.monotonic()
                saved = clip_save_times(work) if not published else []
                video, thumb, dur = self.compositor.compose_episode(script, ep_dir, clips)
            final_mp4, thumb_jpg = active / video.name, active / thumb.name
            compose_sec = time.monotonic() - t_after_render
            timing = {
                "episode_id": episode_id,
                "title": script.title,
                "shots": len(script.shots),
                "duration_sec": round(dur, 2),
                "render_sec": round(render_sec, 1),
                "compose_sec": round(compose_sec, 1),
                "total_sec": round(render_sec + compose_sec, 1),
                "first_clip_sec": round(saved[0] - started, 1) if saved else None,
                "shot_sec": shot_pace(saved),
                "rebuild": published,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            log.info(
                "[%s] Timing summary: shots=%d video=%.1fs render=%.1fm compose=%.1fs total=%.1fm",
                episode_id,
                timing["shots"],
                timing["duration_sec"],
                timing["render_sec"] / 60.0,
                timing["compose_sec"],
                timing["total_sec"] / 60.0,
            )
            try:
                timings_log = self.settings.data_dir / "render_timings.jsonl"
                with timings_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(timing) + "\n")
            except OSError:
                pass
            if self.settings.library_dir is not None:
                archive_episode(active, self.settings.library_dir)
            self.store.set_episode_status(
                episode_id,
                "ready",
                video_path=str(final_mp4),
                thumbnail_path=str(thumb_jpg),
                duration_sec=dur,
            )
            self._maybe_sync_coolify()
            return str(final_mp4), dur
        except Exception as exc:
            log.exception("Failed rendering %s", episode_id)
            if not published:
                self.store.set_episode_status(episode_id, "failed", error=str(exc)[:1000])
            raise

    def _maybe_sync_coolify(self) -> None:
        """If configured with PAWN_COOLIFY_AUTO_SYNC=true, push newly ready episode to Coolify."""
        if not (self.settings.coolify_auto_sync and self.settings.coolify_ssh and self.settings.coolify_app_uuid):
            return
        script_path = Path(__file__).resolve().parent.parent / "scripts" / "sync-to-coolify.sh"
        if not script_path.is_file():
            return
        env = dict(os.environ)
        env["PAWN_DATA_DIR"] = str(self.settings.data_dir)
        env["PAWN_COOLIFY_SSH"] = self.settings.coolify_ssh
        env["PAWN_COOLIFY_APP_UUID"] = self.settings.coolify_app_uuid
        try:
            start = time.monotonic()
            subprocess.run(["bash", str(script_path)], env=env, check=True)
            log.info("Synced finished episodes to Coolify in %.1fs", time.monotonic() - start)
        except Exception as exc:
            log.warning("Coolify auto-sync failed (episode is still saved locally): %s", exc)

    def _spark_mode_ready(self, target_mode: str) -> tuple[bool, str]:
        """Check Spark mode safely without letting a transient outage crash the 24/7 loop."""
        try:
            ready = self.spark_mode.is_ready(target_mode)
            cur = self.spark_mode.current_mode()
            return ready, cur
        except Exception as exc:
            log.warning("Spark mode status check failed (will retry): %s", exc)
            return False, "unreachable"

    def run_forever(
        self,
        *,
        script_buffer: int = 5,
        idle_sleep_sec: float = 20.0,
        max_episodes: int = 0,
    ) -> None:
        """Continuously top up scripts and render episodes indefinitely (or up to max_episodes)."""
        rendered_count = 0
        log.info(
            "Starting Infinite Pawn endless producer (backend=%s, auto_switch=%s, buffer=%d)",
            self.settings.video_backend,
            self.settings.spark_auto_switch,
            script_buffer,
        )
        while max_episodes == 0 or rendered_count < max_episodes:
            counts = self.store.count_by_status()
            queued_scripts = counts.get("scripted", 0) + counts.get("rendering", 0)
            has_submission = self.store.next_pending_submission() is not None

            # Top up scripts when queue is low or a viewer submitted a fresh item
            if queued_scripts < 2 or has_submission:
                if not self.spark_mode.configured or self.settings.spark_auto_switch:
                    can_llm = True
                else:
                    can_llm, _ = self._spark_mode_ready(self.settings.spark_llm_mode)
                if can_llm:
                    target_buffer = script_buffer
                    if max_episodes > 0:
                        target_buffer = min(script_buffer, max_episodes - rendered_count)
                    needed = target_buffer - queued_scripts
                    if needed > 0:
                        try:
                            self.write_batch(count=needed, allow_fallback=not self.spark_mode.configured)
                        except Exception:
                            log.exception("Error while writing script batch")
                elif queued_scripts == 0:
                    log.info("No scripted episodes and Spark not in LLM mode; seeding one fallback script")
                    try:
                        self.write_batch(count=1, allow_fallback=True)
                    except Exception:
                        log.exception("Error while seeding fallback script")

            if self.spark_mode.configured and not self.settings.spark_auto_switch:
                vid_ready, cur_mode = self._spark_mode_ready(self.settings.spark_video_mode)
                if not vid_ready:
                    log.info(
                        "Paused rendering: Spark is in '%s' mode (waiting for '%s'). Existing catalog keeps looping!",
                        cur_mode,
                        self.settings.spark_video_mode,
                    )
                    time.sleep(idle_sleep_sec)
                    continue

            # Atomically claim the next scripted episode so concurrent workers never render the same episode
            nxt = self.store.claim_next_scripted_episode()
            if nxt is None:
                time.sleep(idle_sleep_sec)
                continue

            try:
                self.render_episode(nxt.episode_id, skip_existing=True)
                rendered_count += 1
            except Exception:
                log.exception("Episode render failed; backing off %.0fs", idle_sleep_sec)
                time.sleep(idle_sleep_sec)
