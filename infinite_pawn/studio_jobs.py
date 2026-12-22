"""Durable, local-only generation requests for the render workstation."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
import fcntl
import logging
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import time
from typing import Any

from .media_library import ArchivePending
from .db import episode_status_counts
from .producer import EndlessProducer, archive_full
from .writer import DraftRejected


log = logging.getLogger(__name__)
MAX_RENDER_ATTEMPTS = 3


def producer_processes() -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    out = subprocess.check_output(["ps", "-eo", "pid,etime,args"], text=True, timeout=3)
    for raw in out.splitlines()[1:]:
        parts = raw.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid_s, etime, cmd = parts
        match = re.match(
            r"^(?:(?:\S*/)?python[\d.]*\s+(?:-\S+\s+)*(?:infinite_pawn\.cli|(?:\S*/)?infinite-pawn)|"
            r"(?:\S*/)?infinite-pawn)\s+(?:--verbose\s+|-v\s+)?(produce|render|write|studio-work)\b",
            cmd,
        )
        if match:
            info = {"pid": int(pid_s), "elapsed": etime, "command": match.group(1)}
            if info["command"] == "produce":
                target = re.search(r"(?:^|\s)--max(?:=|\s+)(\d+)\b", cmd)
                info["target"] = int(target.group(1)) if target else 0
            procs.append(info)
    return procs


@contextmanager
def producer_lock(data_dir: Path):
    """Serialize CLI producers and web batches, including the pre-lock legacy process."""
    with (data_dir / "producer.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        others = [p for p in producer_processes() if p["pid"] != os.getpid() and p["command"] != "studio-work"]
        yield not others


class StudioQueue:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS studio_batches (
                    id TEXT PRIMARY KEY, requested INTEGER NOT NULL CHECK (requested BETWEEN 1 AND 500),
                    status TEXT NOT NULL DEFAULT 'queued', error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS studio_batch_episodes (
                    batch_id TEXT NOT NULL REFERENCES studio_batches(id),
                    episode_id TEXT PRIMARY KEY REFERENCES episodes(episode_id)
                );
                CREATE TABLE IF NOT EXISTS studio_render_failures (
                    episode_id TEXT PRIMARY KEY REFERENCES studio_batch_episodes(episode_id),
                    attempts INTEGER NOT NULL, retry_after REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS studio_write_retries (
                    batch_id TEXT PRIMARY KEY REFERENCES studio_batches(id) ON DELETE CASCADE,
                    written INTEGER NOT NULL, delay INTEGER NOT NULL, retry_after REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS studio_batch_members ON studio_batch_episodes(batch_id);
            """)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db_path, timeout=10)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            yield conn

    def enqueue(self, request_id: str, count: int) -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO studio_batches(id, requested) VALUES (?, ?) ON CONFLICT(id) DO NOTHING", (request_id, count))
            row = conn.execute("SELECT requested FROM studio_batches WHERE id = ?", (request_id,)).fetchone()
            if row["requested"] != count:
                raise ValueError("This request already queued a different number of episodes")

    def request_rewrites(self, batch_id: str, episode_ids: list[str]) -> None:
        """Reserve unstarted, generated slots. Keep each script until a replacement passes review."""
        with self.connect() as conn:
            for episode_id in episode_ids:
                changed = conn.execute("""
                    UPDATE episodes SET status = 'rewrite' WHERE episode_id = ?
                    AND status IN ('scripted', 'rewrite') AND submitted_by = ''
                    AND video_path = '' AND thumbnail_path = ''
                    AND episode_id IN (SELECT episode_id FROM studio_batch_episodes WHERE batch_id = ?)
                    AND episode_id NOT IN (SELECT episode_id FROM episode_guest_voices)
                    AND episode_id NOT IN (SELECT episode_id FROM studio_render_failures)
                    AND NOT EXISTS (SELECT 1 FROM submissions WHERE episode_id = episodes.episode_id)
                """, (episode_id, batch_id)).rowcount
                if changed != 1:
                    raise ValueError(f"Slot is not an unstarted generated script: {episode_id}")

    def retry(self, batch_id: str) -> bool:
        with self.connect() as conn:
            changed = conn.execute(
                "UPDATE studio_batches SET status = 'queued', error = '' WHERE id = ? AND status = 'failed'", (batch_id,)
            ).rowcount
            if changed:
                conn.execute("""DELETE FROM studio_render_failures WHERE episode_id IN
                                (SELECT episode_id FROM studio_batch_episodes WHERE batch_id = ?)""", (batch_id,))
            return bool(changed)

    def retry_episode(self, batch_id: str, episode_id: str) -> bool:
        with self.connect() as conn:
            changed = conn.execute("""
                UPDATE episodes SET status = 'scripted', error = '' WHERE episode_id = ? AND status = 'failed'
                AND episode_id IN (SELECT episode_id FROM studio_batch_episodes WHERE batch_id = ?)
            """, (episode_id, batch_id)).rowcount
            if changed:
                conn.execute("DELETE FROM studio_render_failures WHERE episode_id = ?", (episode_id,))
                conn.execute("UPDATE studio_batches SET status = 'queued', error = '' WHERE id = ? AND status = 'failed'",
                             (batch_id,))
            return bool(changed)

    def failed_members(self) -> dict[str, dict]:
        with self.connect() as conn:
            return {row["episode_id"]: dict(row) for row in conn.execute("""
                SELECT m.episode_id, m.batch_id, coalesce(f.attempts, 0) AS attempts
                FROM studio_batch_episodes m JOIN episodes e USING (episode_id)
                LEFT JOIN studio_render_failures f USING (episode_id) WHERE e.status = 'failed'
            """)}

    def overview(self) -> tuple[dict[str, int], list[dict]]:
        with self.connect() as conn:
            # A script can be saved mid-refresh. Count both stages in the same snapshot.
            conn.execute("BEGIN")
            counts = episode_status_counts(conn)
            rows = conn.execute("""
                SELECT b.*, count(CASE WHEN e.status != 'rewrite' THEN 1 END) AS written,
                       b.requested - count(CASE WHEN e.status != 'rewrite' THEN 1 END) AS unwritten,
                       count(CASE WHEN e.status = 'scripted' THEN 1 END) AS waiting_to_render,
                       count(CASE WHEN e.status = 'rendering' THEN 1 END) AS rendering,
                       count(CASE WHEN e.status = 'archiving' THEN 1 END) AS archiving,
                       count(CASE WHEN e.status = 'failed' THEN 1 END) AS failed,
                       count(CASE WHEN e.status IN ('ready','retired') THEN 1 END) AS finished
                FROM studio_batches b LEFT JOIN studio_batch_episodes m ON m.batch_id = b.id
                LEFT JOIN episodes e ON e.episode_id = m.episode_id
                WHERE b.status != 'complete' OR b.id IN (SELECT id FROM studio_batches ORDER BY rowid DESC LIMIT 10)
                GROUP BY b.id ORDER BY b.rowid DESC
            """)
            return counts, [dict(row) for row in rows]

    def pending(self) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("""
                SELECT b.* FROM studio_batches b LEFT JOIN studio_write_retries w ON w.batch_id = b.id
                WHERE b.status = 'running' OR (b.status = 'queued' AND coalesce(w.retry_after, 0) <= ?)
                ORDER BY (b.status = 'running') DESC, b.rowid LIMIT 1
            """, (time.time(),)).fetchone()

    def set_status(self, batch_id: str, status: str, error: str = "") -> None:
        with self.connect() as conn:
            conn.execute("UPDATE studio_batches SET status = ?, error = ? WHERE id = ?", (status, error, batch_id))

    def episodes(self, batch_id: str) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute("""
                SELECT e.episode_id, e.status, coalesce(f.attempts, 0) AS attempts,
                       coalesce(f.retry_after, 0) AS retry_after FROM studio_batch_episodes m
                JOIN episodes e ON e.episode_id = m.episode_id LEFT JOIN studio_render_failures f USING (episode_id)
                WHERE m.batch_id = ? ORDER BY m.rowid
            """, (batch_id,)).fetchall()

    def process(self, producer: EndlessProducer) -> None:
        # Called under the exclusive producer lock. A restarted worker resumes the mapped scripts and clips.
        job = self.pending()
        if job is None:
            return
        batch_id = job["id"]
        # Only a previously running job can be draining saved scripts after a writer error.
        error = job["error"] if job["status"] == "running" else ""
        self.set_status(batch_id, "running", error)
        if (producer.settings.writer_provider == "openai" and not error
                and len(self.episodes(batch_id)) < job["requested"]):
            # Keep one writer for cadence and duplicate checks. The renderer only sees
            # complete scripts committed with their batch membership in one transaction.
            log.info("Studio batch %s: writing with OpenAI alongside rendering", batch_id)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="scriptwriter") as pool:
                writing = pool.submit(self._write_remaining, producer, job)
                self._render_available(producer, job, writing=writing)
                writing.result()
        else:
            # The local writer must release Spark before video work can start.
            error = error or self._write_remaining(producer, job)
            self._render_available(producer, job, write_error=error)

    def _write_remaining(self, producer: EndlessProducer, job: sqlite3.Row) -> str:
        batch_id = job["id"]
        # A failed premise must not abandon the remaining slots. Keep the LLM
        # warm for the entire writing phase, even when a slot needs a fresh pitch.
        write_error = ""
        misses = 0
        with producer.writing_session():
            while not write_error:
                before = len(self.episodes(batch_id))
                remaining = job["requested"] - before
                if remaining <= 0:
                    break
                try:
                    producer.write_batch(count=remaining, allow_fallback=False, studio_batch_id=batch_id)
                    break
                except Exception as exc:
                    misses = 1 if len(self.episodes(batch_id)) > before else misses + 1
                    if isinstance(exc, DraftRejected) and producer.settings.writer_provider == "local":
                        log.warning("Batch %s rejected draft group %d: %s", batch_id, misses, exc)
                        if misses >= 3:
                            # Yield Spark to scripts already saved. The timer will pick up
                            # the unwritten balance after rendering, even across a restart.
                            break
                        continue
                    log.exception("Script attempt %d failed in batch %s", misses, batch_id)
                    if misses >= 3:
                        write_error = f"Writing paused after repeated failures: {exc}"[:500]
                        self.set_status(batch_id, "running", write_error)
                        break
        return write_error

    def _render_available(self, producer: EndlessProducer, job: sqlite3.Row, *,
                          writing: Future[str] | None = None, write_error: str = "") -> None:
        batch_id = job["id"]
        archive_retry: dict[str, float] = {}
        while True:
            if writing is not None and writing.done():
                write_error = writing.result()
                writing = None
            # Re-query after each episode. A retry due in 30 seconds should not
            # wait for the entire queue to finish, or skip a manual Studio retry.
            now = time.time()
            eligible = [row for row in self.episodes(batch_id)
                        if row["status"] not in ("ready", "retired") and row["attempts"] < MAX_RENDER_ATTEMPTS
                        and not (row["status"] == "rewrite" and (writing is not None or write_error))
                        and row["retry_after"] <= now and archive_retry.get(row["episode_id"], 0) <= now]
            if not eligible:
                if writing is not None:
                    # Re-read membership after every wait, including the final commit.
                    wait([writing], timeout=1)
                    continue
                break
            priority = {"archiving": 0, "rendering": 1, "failed": 2}
            ep = min(eligible, key=lambda row: priority.get(row["status"], 3))
            if ep["status"] == "rewrite":
                # Wait until we reach the first affected slot, then handle all
                # pending rewrites together during one writer session.
                failed_rewrites = []
                consecutive_failures = 0
                with producer.writing_session():
                    for row in eligible:
                        if row["status"] != "rewrite":
                            continue
                        for attempt in range(1, 4):
                            try:
                                producer.rewrite_episode(row["episode_id"])
                                consecutive_failures = 0
                                break
                            except Exception as exc:
                                log.exception("Rewrite %d failed for %s", attempt, row["episode_id"])
                                if attempt == 3:
                                    failed_rewrites.append(row["episode_id"])
                                    consecutive_failures += 1
                                    write_error = f"Rewrite paused for {', '.join(failed_rewrites)}: {exc}"[:500]
                                    self.set_status(batch_id, "running", write_error)
                        # One bad premise shouldn't block another. Stop this writing
                        # session if several consecutive slots exhaust their retries.
                        if consecutive_failures >= 2:
                            break
                continue
            if ep["status"] not in ("archiving", "rendering") and archive_full(producer.store, producer.settings.data_dir):
                log.warning("Holding new renders until the archive backlog drains or space recovers")
                return
            episode_id = ep["episode_id"]
            try:
                producer.render_episode(episode_id, skip_existing=True)
            except ArchivePending as exc:
                log.warning("%s", exc)
                archive_retry[episode_id] = time.time() + 60
            except Exception as exc:
                log.exception("Render failed for %s in batch %s", episode_id, batch_id)
                with self.connect() as conn:
                    # The renderer can fail before entering video mode. Record those failures here too.
                    conn.execute("UPDATE episodes SET status = 'failed', error = ? WHERE episode_id = ? AND status != 'ready'",
                                 (str(exc)[:1000], episode_id))
                    attempts = ep["attempts"] + 1
                    conn.execute("""
                        INSERT INTO studio_render_failures VALUES (?, ?, ?) ON CONFLICT(episode_id) DO UPDATE SET
                        attempts = excluded.attempts, retry_after = excluded.retry_after
                    """, (episode_id, attempts, time.time() + 30 * 2 ** ep["attempts"]))
            else:
                with self.connect() as conn:
                    conn.execute("DELETE FROM studio_render_failures WHERE episode_id = ?", (episode_id,))

        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            unfinished = conn.execute("""
                SELECT count(*) AS total, count(CASE WHEN e.status IN ('ready','retired') THEN 1 END) AS ready,
                       count(CASE WHEN e.status NOT IN ('ready','retired','rewrite') AND coalesce(f.attempts, 0) < ? THEN 1 END) AS retryable
                FROM studio_batch_episodes m JOIN episodes e USING (episode_id)
                LEFT JOIN studio_render_failures f USING (episode_id) WHERE m.batch_id = ?
            """, (MAX_RENDER_ATTEMPTS, batch_id)).fetchone()
            if (producer.settings.writer_provider == "local" and unfinished["total"] < job["requested"]
                    and not write_error and not unfinished["retryable"]):
                # Cool down only this batch. Reset the delay as soon as a new script sticks.
                previous = conn.execute("SELECT written, delay FROM studio_write_retries WHERE batch_id = ?",
                                        (batch_id,)).fetchone()
                delay = 60
                if previous and previous["written"] == unfinished["total"]:
                    delay = min(previous["delay"] * 2, 1800)
                conn.execute("INSERT OR REPLACE INTO studio_write_retries VALUES (?, ?, ?, ?)",
                             (batch_id, unfinished["total"], delay, time.time() + delay))
                message = "Drafts rejected. Studio will automatically retry the remaining scripts."
                conn.execute("UPDATE studio_batches SET status = 'queued', error = ? WHERE id = ?",
                             (message, batch_id))
                log.info("Studio batch %s: retrying unfinished scripts after %ds", batch_id, delay)
                return
            if unfinished["total"] == job["requested"] or write_error:
                conn.execute("DELETE FROM studio_write_retries WHERE batch_id = ?", (batch_id,))
            if unfinished["ready"] == job["requested"]:
                conn.execute("UPDATE studio_batches SET status = 'complete', error = '' WHERE id = ?", (batch_id,))
            elif not unfinished["retryable"]:
                error = write_error or f'{unfinished["total"] - unfinished["ready"]} episode(s) exhausted render retries'
                conn.execute("UPDATE studio_batches SET status = 'failed', error = ? WHERE id = ?", (error, batch_id))
