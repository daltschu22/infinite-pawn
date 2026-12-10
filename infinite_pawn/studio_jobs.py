"""Durable, local-only generation requests for the render workstation."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import logging
import os
from pathlib import Path
import re
import sqlite3
import subprocess
from typing import Any

from .db import episode_status_counts
from .producer import EndlessProducer


log = logging.getLogger(__name__)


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
                CREATE INDEX IF NOT EXISTS studio_batch_members ON studio_batch_episodes(batch_id);
            """)

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def enqueue(self, request_id: str, count: int) -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO studio_batches(id, requested) VALUES (?, ?) ON CONFLICT(id) DO NOTHING", (request_id, count))
            row = conn.execute("SELECT requested FROM studio_batches WHERE id = ?", (request_id,)).fetchone()
            if row["requested"] != count:
                raise ValueError("This request already queued a different number of episodes")

    def retry(self, batch_id: str) -> bool:
        with self.connect() as conn:
            return conn.execute(
                "UPDATE studio_batches SET status = 'queued', error = '' WHERE id = ? AND status = 'failed'", (batch_id,)
            ).rowcount == 1

    def overview(self) -> tuple[dict[str, int], list[dict]]:
        with self.connect() as conn:
            # A script can be saved mid-refresh. Count both stages in the same snapshot.
            conn.execute("BEGIN")
            counts = episode_status_counts(conn)
            rows = conn.execute("""
                SELECT b.*, count(e.episode_id) AS written,
                       b.requested - count(e.episode_id) AS unwritten,
                       count(CASE WHEN e.status = 'scripted' THEN 1 END) AS waiting_to_render,
                       count(CASE WHEN e.status = 'rendering' THEN 1 END) AS rendering,
                       count(CASE WHEN e.status = 'failed' THEN 1 END) AS failed,
                       count(CASE WHEN e.status = 'ready' THEN 1 END) AS finished
                FROM studio_batches b LEFT JOIN studio_batch_episodes m ON m.batch_id = b.id
                LEFT JOIN episodes e ON e.episode_id = m.episode_id
                WHERE b.status != 'complete' OR b.id IN (SELECT id FROM studio_batches ORDER BY rowid DESC LIMIT 10)
                GROUP BY b.id ORDER BY b.rowid DESC
            """)
            return counts, [dict(row) for row in rows]

    def pending(self) -> sqlite3.Row | None:
        with self.connect() as conn:
            return conn.execute("""
                SELECT * FROM studio_batches WHERE status IN ('running', 'queued')
                ORDER BY (status = 'running') DESC, rowid LIMIT 1
            """).fetchone()

    def set_status(self, batch_id: str, status: str, error: str = "") -> None:
        with self.connect() as conn:
            conn.execute("UPDATE studio_batches SET status = ?, error = ? WHERE id = ?", (status, error, batch_id))

    def episodes(self, batch_id: str) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute("""
                SELECT e.episode_id, e.status FROM studio_batch_episodes m
                JOIN episodes e ON e.episode_id = m.episode_id WHERE m.batch_id = ? ORDER BY m.rowid
            """, (batch_id,)).fetchall()

    def process(self, producer: EndlessProducer) -> None:
        # Called under the exclusive producer lock. A restarted worker resumes the mapped scripts and clips.
        job = self.pending()
        if job is None:
            return
        batch_id = job["id"]
        self.set_status(batch_id, "running")
        try:
            remaining = job["requested"] - len(self.episodes(batch_id))
            if remaining:
                producer.write_batch(count=remaining, allow_fallback=False, studio_batch_id=batch_id)
            for ep in self.episodes(batch_id):
                if ep["status"] != "ready":
                    producer.render_episode(ep["episode_id"], skip_existing=True)
            self.set_status(batch_id, "complete")
        except Exception as exc:
            log.exception("Generation batch %s failed", batch_id)
            self.set_status(batch_id, "failed", str(exc)[:500])
