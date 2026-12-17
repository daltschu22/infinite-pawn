"""Continuous 24/7 producer loop that writes scripts and renders episodes while respecting Spark GPU modes."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
import subprocess
import time
from typing import Any

from . import cast_denoise
from .backends import cast_refinement_enabled, create_backend
from .compositor import EpisodeCompositor, probe_duration
from .config import Settings
from .db import Store
from .media_checks import check_media, file_hash
from .media_library import ArchivePending, archive_episode, render_workspace, write_metadata
from .models import EpisodeScript
from .render_timing import clip_save_times, mark_render_start, shot_pace
from .renderer import EpisodeRenderer
from .spark_mode import SparkModeClient
from .writer import EpisodeWriter
from .writer_runtime import writer_settings


log = logging.getLogger(__name__)


def publish_catalog(settings: Settings, store: Store, *, pending_only: bool = False) -> None:
    pending = store.publication_status()
    cleanup_only = pending_only and not any(not row["published_at"] for row in pending.values())
    if cleanup_only and not (settings.active_episodes and store.station_cleanup_due()):
        return
    script = Path(__file__).resolve().parent.parent / "scripts" / "sync-to-coolify.sh"
    env = dict(os.environ, PAWN_DATA_DIR=str(settings.data_dir), PAWN_COOLIFY_SSH=settings.coolify_ssh,
               PAWN_COOLIFY_APP_UUID=settings.coolify_app_uuid, PAWN_ACTIVE_EPISODES=str(settings.active_episodes))
    # The automatic publisher isolates file errors and acknowledgements by revision.
    # An explicit full sync still reconciles the whole library (including submissions).
    targets = [key for key, row in pending.items() if not row["published_at"]] if pending_only else [None]
    if cleanup_only:
        targets = [None]
    failures = []
    for target in targets:
        args = ["bash", str(script)]
        if cleanup_only:
            args.append("--cleanup")
        elif target is not None:
            args.extend(["--episode", target])
        try:
            result = subprocess.run(args, capture_output=True, text=True, env=env, timeout=600)
            if result.returncode:
                raise RuntimeError((result.stderr or result.stdout).strip()[-500:] or "Coolify sync failed")
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            store.publish_failed({target: pending[target]} if target else pending, str(exc))
            failures.append(f"{target or 'catalog'}: {exc}")
    if failures:
        raise RuntimeError(" | ".join(failures))


def archive_full(store: Store, data_dir: Path) -> bool:
    waiting = store.count_by_status().get("archiving", 0)
    return waiting >= 4 or (waiting > 0 and shutil.disk_usage(data_dir).free < 5 * 1024**3)


class EndlessProducer:
    """Orchestrates endless Pawn Stars generation with graceful Spark GPU mode cooperation."""

    def __init__(self, settings: Settings, bible: dict[str, Any], store: Store, *, publish_inline: bool = True):
        self.publish_inline = publish_inline
        self.settings = settings
        self.bible = bible
        self.store = store
        self._writer_stack: ExitStack | None = None
        self._writer: EpisodeWriter | None = None
        self.backend = create_backend(settings)
        self.spark_mode = SparkModeClient(settings.spark_mode_url)
        self.renderer = EpisodeRenderer(settings, bible, self.backend, store=store, spark_mode=self.spark_mode)
        self.compositor = EpisodeCompositor(settings, bible, store=store)

    @contextmanager
    def writing_session(self):
        """Lazily load once across retries and release before the video phase."""
        if self._writer_stack is not None:
            yield
            return
        with ExitStack() as stack:
            self._writer_stack = stack
            try:
                yield
            finally:
                self._writer = None
                self._writer_stack = None

    def session_writer(self) -> EpisodeWriter:
        if self._writer_stack is None:
            raise RuntimeError("Open a writing session first")
        if self._writer is None:
            cfg = self._writer_stack.enter_context(writer_settings(self.settings, self.spark_mode))
            self._writer = EpisodeWriter(cfg, self.bible)
        return self._writer

    def write_batch(
        self,
        count: int = 3,
        *,
        allow_fallback: bool = True,
        priority_submission_id: int | None = None,
        studio_batch_id: str | None = None,
    ) -> list[EpisodeScript]:
        """Write `count` new episodes, prioritizing `priority_submission_id` or oldest pending viewer submission."""
        with self.writing_session():
            return self._write_batch(count, allow_fallback, priority_submission_id, studio_batch_id)

    def _write_batch(self, count: int, allow_fallback: bool, priority_submission_id: int | None,
                     studio_batch_id: str | None) -> list[EpisodeScript]:
        written: list[EpisodeScript] = []
        pending_priority = priority_submission_id
        # The producer lock serializes writers. Only saved scripts advance the
        # cadence, even when Studio resumes a partially written batch.
        prior = sum(n for status, n in self.store.count_by_status().items() if status != "cancelled")
        for number in range(prior + 1, prior + count + 1):
            started = time.monotonic()
            recent = self.store.recent_scripts(limit=150)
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
            script = self.session_writer().write_episode(
                recent_items=[row["item_name"] for row in recent],
                recent_scripts=recent,
                ledger_items=ledger,
                requested_item=sub.item_name if sub else "",
                requested_price=sub.asking_price if sub else None,
                submitted_by=sub.submitted_by if sub else "",
                notes=sub.notes if sub else "",
                comedic=number % 3 != 0,
                allow_fallback=allow_fallback,
            )
            self.store.save_script(script, studio_batch_id=studio_batch_id)
            if sub:
                self.store.mark_submission_scripted(sub.id, script.episode_id)
            if script.comedy_angle:
                log.info("[%s] Deadpan comedy on deal %d (%s)", script.episode_id, number, script.comedy_angle)
            log.info("Scripted [%s]: %s (ask $%s -> offer $%s, closed=%s)", script.episode_id, script.item_name, f"{script.asking_price:,}", f"{script.final_offer:,}", script.deal_closed)
            log.info("[%s] Script saved in %.1fs", script.episode_id, time.monotonic() - started)
            written.append(script)
        return written

    def rewrite_episode(self, episode_id: str) -> None:
        """Regenerate an unstarted Studio slot without advancing the comedy cadence."""
        previous = self.store.get_episode(episode_id)
        if not previous or previous.status != "rewrite" or previous.submitted_by:
            raise ValueError(f"Not a pending script replacement: {episode_id}")
        active = self.settings.episodes_dir / episode_id
        library = self.settings.library_dir
        if active.exists() or active.is_symlink() or (library and (library / episode_id).exists()):
            raise ValueError(f"Refusing to replace a script with existing assets: {episode_id}")
        recent = self.store.recent_scripts(limit=150)
        with self.writing_session():
            script = self.session_writer().write_episode(
                recent_items=[row["item_name"] for row in recent], recent_scripts=recent,
                ledger_items=[row["item_name"] for row in self.store.shop_ledger()["inventory"][:10]],
                comedic=bool(json.loads(previous.script_json).get("comedy_angle")), allow_fallback=False,
            )
        script.episode_id = episode_id
        self.store.replace_pending_script(previous, script)
        log.info("[%s] Replaced pending script with %s", episode_id, script.title)

    def render_episode(self, episode_id: str, *, skip_existing: bool = True) -> tuple[str, float]:
        """Render and compose one scripted episode into a broadcast MP4."""
        rec = self.store.get_episode(episode_id)
        if not rec or rec.status in ("retired", "rewrite"):
            raise ValueError(f"Episode not found: {episode_id}")
        script = EpisodeScript.from_dict(json.loads(rec.script_json))

        active = self.settings.episodes_dir / episode_id
        checkpoint = active / "render-complete.json"
        script_hash = hashlib.sha256(rec.script_json.encode()).hexdigest()
        final = active / "episode.mp4"
        if skip_existing and rec.status != "ready" and final.is_file():
            if checkpoint.is_file():
                completed = json.loads(checkpoint.read_text())
                if (completed["episode_id"] == episode_id and final.stat().st_size == completed["bytes"]
                        and completed.get("script_hash", script_hash) == script_hash
                        and ("video_hash" not in completed or completed["video_hash"] == file_hash(final))):
                    if "video_hash" not in completed:
                        check_media(final)
                    return self._finish_archive(episode_id, active, completed["duration_sec"])
                if rec.status == "archiving":
                    raise ArchivePending(f"{episode_id}: completed archive checkpoint needs review")
            elif self.settings.library_dir and (self.settings.library_dir / episode_id / "episode.mp4").is_file():
                # A pre-checkpoint worker could stop after the NAS rename. Verify the existing
                # archive against the original workspace before adding any new metadata to it.
                duration = probe_duration(final)
                if duration > 0:
                    check_media(final)
                    return self._finish_archive(episode_id, active, duration)

        if rec.status == "archiving" and (not active.is_dir() or not (active / "episode.mp4").is_file()):
            raise ArchivePending(f"{episode_id} is waiting for its completed archive")

        if self.spark_mode.configured:
            if self.settings.spark_auto_switch:
                log.info("Switching Spark to video mode (%s)", self.settings.spark_video_mode)
                self.spark_mode.switch_to(self.settings.spark_video_mode)
            elif not self.spark_mode.is_ready(self.settings.spark_video_mode):
                raise RuntimeError(
                    f"Spark is currently in mode '{self.spark_mode.current_mode()}', "
                    f"not '{self.settings.spark_video_mode}' (set PAWN_SPARK_AUTO_SWITCH=true to switch automatically)"
                )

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
                write_metadata(work / "script.json", script.to_dict())
                write_metadata(work / "render-complete.json", {
                    "episode_id": episode_id, "duration_sec": dur, "bytes": video.stat().st_size,
                    "script_hash": script_hash, "video_hash": file_hash(video),
                    # Capture render settings with the master. An episode's creation
                    # time and the current environment cannot establish its version.
                    "render_settings": {
                        "backend": self.settings.video_backend,
                        "mode": self.settings.video_mode,
                        "video_lora": Path(self.settings.video_lora).name,
                        "cast_audio_refine": cast_refinement_enabled(self.settings),
                        "cast_denoise": "DeepFilterNet3" if cast_denoise.enabled(self.settings) else "",
                    },
                })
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
            return self._finish_archive(episode_id, active, dur)
        except ArchivePending:
            raise
        except Exception as exc:
            log.exception("Failed rendering %s", episode_id)
            if not published:
                self.store.set_episode_status(episode_id, "failed", error=str(exc)[:1000])
            raise

    def _finish_archive(self, episode_id: str, active: Path, duration: float) -> tuple[str, float]:
        if self.settings.library_dir is not None:
            try:
                archive_episode(active, self.settings.library_dir)
                if not (active / "script.json").is_file():
                    record = self.store.get_episode(episode_id)
                    write_metadata(active / "script.json", json.loads(record.script_json))
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.store.set_episode_status(episode_id, "archiving", error=str(exc)[:1000])
                raise ArchivePending(f"{episode_id} is waiting for archive: {exc}") from exc
        final = active / "episode.mp4"
        self.store.set_episode_status(episode_id, "ready", video_path=str(final),
                                      thumbnail_path=str(active / "thumbnail.jpg"), duration_sec=duration)
        self._maybe_sync_coolify()
        return str(final), duration

    def _maybe_sync_coolify(self) -> None:
        if self.publish_inline and self.settings.coolify_auto_sync:
            try:
                publish_catalog(self.settings, self.store, pending_only=True)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                log.warning("Publish queued for retry: %s", exc)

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
        retry_archive = 0.0
        log.info(
            "Starting Infinite Pawn endless producer (backend=%s, auto_switch=%s, buffer=%d)",
            self.settings.video_backend,
            self.settings.spark_auto_switch,
            script_buffer,
        )
        while max_episodes == 0 or rendered_count < max_episodes:
            counts = self.store.count_by_status()
            # This loop runs under the CLI producer lock. Finish interrupted work first.
            interrupted = self.store.list_episodes(status="rendering", limit=1)
            if not interrupted and time.monotonic() >= retry_archive:
                interrupted = self.store.list_episodes(status="archiving", limit=1)
            if interrupted:
                try:
                    self.render_episode(interrupted[0].episode_id)
                    rendered_count += 1
                except ArchivePending as exc:
                    log.warning("%s", exc)
                    retry_archive = time.monotonic() + 60
                except Exception as exc:
                    log.warning("Could not resume %s: %s", interrupted[0].episode_id, exc)
                    time.sleep(idle_sleep_sec)
                continue
            if archive_full(self.store, self.settings.data_dir):
                time.sleep(idle_sleep_sec)
                continue
            queued_scripts = counts.get("scripted", 0) + counts.get("rendering", 0)
            has_submission = self.store.next_pending_submission() is not None

            # Top up scripts when queue is low or a viewer submitted a fresh item
            if queued_scripts < 2 or has_submission:
                if (self.settings.writer_provider == "openai" or not self.spark_mode.configured
                        or self.settings.spark_auto_switch):
                    can_llm = True
                else:
                    can_llm, _ = self._spark_mode_ready("idle" if self.settings.writer_lora else self.settings.spark_llm_mode)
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
                elif queued_scripts == 0 and not self.settings.writer_lora:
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
