"""SQLite state store for scripts, rendered episodes, viewer submissions, and shop ledger."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from .models import EpisodeRecord, EpisodeScript, SubmissionRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    asking_price INTEGER NOT NULL,
                    appraised_value INTEGER NOT NULL,
                    final_offer INTEGER NOT NULL,
                    deal_closed INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    script_json TEXT NOT NULL,
                    video_path TEXT NOT NULL DEFAULT '',
                    thumbnail_path TEXT NOT NULL DEFAULT '',
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    submitted_by TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    rendered_at TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_name TEXT NOT NULL,
                    asking_price INTEGER NOT NULL,
                    submitted_by TEXT NOT NULL DEFAULT 'Walk-In Viewer',
                    notes TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    episode_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    # --- Episodes ---

    def save_script(self, script: EpisodeScript) -> EpisodeRecord:
        now = _utc_now()
        payload = json.dumps(script.to_dict(), ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, title, item_name, asking_price, appraised_value,
                    final_offer, deal_closed, status, script_json, submitted_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'scripted', ?, ?, ?)
                ON CONFLICT(episode_id) DO UPDATE SET
                    title=excluded.title,
                    item_name=excluded.item_name,
                    asking_price=excluded.asking_price,
                    appraised_value=excluded.appraised_value,
                    final_offer=excluded.final_offer,
                    deal_closed=excluded.deal_closed,
                    script_json=excluded.script_json
                """,
                (
                    script.episode_id,
                    script.title,
                    script.item_name,
                    script.asking_price,
                    script.appraised_value,
                    script.final_offer,
                    1 if script.deal_closed else 0,
                    payload,
                    script.submitted_by,
                    now,
                ),
            )
        rec = self.get_episode(script.episode_id)
        assert rec is not None
        return rec

    def _row_to_episode(self, row: sqlite3.Row) -> EpisodeRecord:
        return EpisodeRecord(
            episode_id=row["episode_id"],
            title=row["title"],
            item_name=row["item_name"],
            asking_price=row["asking_price"],
            appraised_value=row["appraised_value"],
            final_offer=row["final_offer"],
            deal_closed=bool(row["deal_closed"]),
            status=row["status"],
            script_json=row["script_json"],
            video_path=row["video_path"],
            thumbnail_path=row["thumbnail_path"],
            duration_sec=float(row["duration_sec"]),
            submitted_by=row["submitted_by"],
            error=row["error"],
            created_at=row["created_at"],
            rendered_at=row["rendered_at"],
        )

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
        return self._row_to_episode(row) if row else None

    def set_episode_status(
        self,
        episode_id: str,
        status: str,
        *,
        video_path: str | None = None,
        thumbnail_path: str | None = None,
        duration_sec: float | None = None,
        error: str = "",
    ) -> None:
        fields = ["status = ?", "error = ?"]
        values: list[Any] = [status, error]
        if video_path is not None:
            fields.append("video_path = ?")
            values.append(video_path)
        if thumbnail_path is not None:
            fields.append("thumbnail_path = ?")
            values.append(thumbnail_path)
        if duration_sec is not None:
            fields.append("duration_sec = ?")
            values.append(duration_sec)
        if status == "ready":
            fields.append("rendered_at = ?")
            values.append(_utc_now())
        values.append(episode_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE episodes SET {', '.join(fields)} WHERE episode_id = ?", values)

    def next_unrendered_episode(self) -> EpisodeRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM episodes
                WHERE status IN ('scripted', 'rendering')
                ORDER BY CASE WHEN submitted_by != '' THEN 0 ELSE 1 END, created_at ASC
                LIMIT 1
                """
            ).fetchone()
        return self._row_to_episode(row) if row else None

    def list_episodes(self, status: str | None = None, limit: int = 100) -> list[EpisodeRecord]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM episodes WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM episodes ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def list_ready_episodes_chronological(self) -> list[EpisodeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE status = 'ready' AND video_path != '' ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def recent_item_names(self, limit: int = 40) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item_name FROM episodes ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r["item_name"]) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM episodes GROUP BY status").fetchall()
        return {str(r["status"]): int(r["cnt"]) for r in rows}

    def shop_ledger(self) -> dict[str, Any]:
        """Aggregate cash spent, deals made vs walked, and cursed inventory currently in the shop."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT episode_id, title, item_name, asking_price, appraised_value,
                       final_offer, deal_closed, status, submitted_by, rendered_at
                FROM episodes
                ORDER BY created_at DESC
                """
            ).fetchall()
        deals_closed = [dict(r) for r in rows if r["deal_closed"]]
        walk_outs = [dict(r) for r in rows if not r["deal_closed"]]
        total_spent = sum(int(r["final_offer"]) for r in deals_closed)
        total_asked = sum(int(r["asking_price"]) for r in rows)
        return {
            "total_deals_evaluated": len(rows),
            "deals_closed": len(deals_closed),
            "walk_outs": len(walk_outs),
            "total_cash_spent": total_spent,
            "total_delusional_asking": total_asked,
            "average_discount_pct": (
                round(100.0 * (1.0 - (total_spent / max(1, sum(int(r["asking_price"]) for r in deals_closed)))), 1)
                if deals_closed
                else 0.0
            ),
            "inventory": [
                {
                    "episode_id": r["episode_id"],
                    "item_name": r["item_name"],
                    "asking_price": r["asking_price"],
                    "paid": r["final_offer"],
                    "appraised_value": r["appraised_value"],
                    "status": r["status"],
                    "submitted_by": r["submitted_by"],
                }
                for r in deals_closed[:50]
            ],
        }

    # --- Viewer Item Submissions ---

    def add_submission(
        self,
        item_name: str,
        asking_price: int,
        submitted_by: str = "Walk-In Viewer",
        notes: str = "",
    ) -> SubmissionRecord:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO submissions (item_name, asking_price, submitted_by, notes, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (item_name.strip(), max(1, int(asking_price)), submitted_by.strip() or "Walk-In Viewer", notes.strip(), now),
            )
            sub_id = cur.lastrowid
            row = conn.execute("SELECT * FROM submissions WHERE id = ?", (sub_id,)).fetchone()
        assert row is not None
        return self._row_to_submission(row)

    def _row_to_submission(self, row: sqlite3.Row) -> SubmissionRecord:
        return SubmissionRecord(
            id=int(row["id"]),
            item_name=row["item_name"],
            asking_price=int(row["asking_price"]),
            submitted_by=row["submitted_by"],
            notes=row["notes"],
            status=row["status"],
            episode_id=row["episode_id"],
            created_at=row["created_at"],
        )

    def next_pending_submission(self) -> SubmissionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM submissions WHERE status = 'pending' ORDER BY id ASC LIMIT 1"
            ).fetchone()
        return self._row_to_submission(row) if row else None

    def mark_submission_scripted(self, submission_id: int, episode_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE submissions SET status = 'scripted', episode_id = ? WHERE id = ?",
                (episode_id, submission_id),
            )

    def list_submissions(self, limit: int = 30) -> list[SubmissionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM submissions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_submission(r) for r in rows]
