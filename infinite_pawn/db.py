"""SQLite state store for scripts, rendered episodes, viewer submissions, and shop ledger."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import random
import sqlite3
from typing import Any

from .models import EpisodeRecord, EpisodeScript, SubmissionRecord


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def episode_status_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return dict(conn.execute("SELECT status, COUNT(*) FROM episodes GROUP BY status"))


class Store:
    def __init__(self, db_path: Path, *, read_only: bool = False):
        self.db_path = db_path
        self.read_only = read_only
        if read_only:
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        target = self.db_path.resolve().as_uri() + "?mode=ro" if self.read_only else self.db_path
        with closing(sqlite3.connect(target, uri=self.read_only, timeout=30)) as conn, conn:
            if not self.read_only:
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn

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

                CREATE TABLE IF NOT EXISTS episode_publication (
                    episode_id TEXT PRIMARY KEY, revision TEXT NOT NULL, published_at TEXT, error TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS episode_retirement_queue (
                    episode_id TEXT PRIMARY KEY REFERENCES episodes(episode_id) ON DELETE CASCADE,
                    revision TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episode_retirements (
                    episode_id TEXT PRIMARY KEY,
                    revision TEXT NOT NULL,
                    retired_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    cleanup_after TEXT NOT NULL DEFAULT (datetime('now', '+15 minutes')),
                    removed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS episode_openings (
                    episode_id TEXT PRIMARY KEY,
                    cue TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episode_beds (
                    episode_id TEXT PRIMARY KEY,
                    first_cue TEXT NOT NULL,
                    second_cue TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS episode_guest_voices (
                    episode_id TEXT NOT NULL, role TEXT NOT NULL, voice TEXT NOT NULL,
                    PRIMARY KEY (episode_id, role), UNIQUE (episode_id, voice)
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

                CREATE TABLE IF NOT EXISTS channel_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_episode_id TEXT NOT NULL DEFAULT '',
                    started_at REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS episode_votes (
                    episode_id TEXT PRIMARY KEY,
                    robbery INTEGER NOT NULL DEFAULT 0,
                    fair_deal INTEGER NOT NULL DEFAULT 0,
                    call_buddy INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    # --- Episodes ---

    def opening_cue(self, episode_id: str, cues: tuple[str, ...]) -> str:
        """Reserve a random opening once per episode, including across producer restarts."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            assigned = conn.execute("SELECT cue FROM episode_openings WHERE episode_id = ?", (episode_id,)).fetchone()
            if assigned and assigned["cue"] in cues:
                return assigned["cue"]
            previous = conn.execute("""
                SELECT o.cue FROM episode_openings o LEFT JOIN episodes e USING (episode_id)
                WHERE o.episode_id != ? AND (e.status IS NULL OR e.status != 'failed')
                ORDER BY o.rowid DESC LIMIT 1
            """, (episode_id,)).fetchone()
            choices = [cue for cue in cues if previous is None or cue != previous["cue"]]
            cue = random.choice(choices or cues)
            conn.execute("""INSERT INTO episode_openings (episode_id, cue) VALUES (?, ?)
                            ON CONFLICT(episode_id) DO UPDATE SET cue=excluded.cue""", (episode_id, cue))
            return cue

    def background_cues(self, episode_id: str, cues: tuple[str, ...]) -> tuple[str, ...]:
        """Reserve the walk-in and negotiation beds. Retries reuse the same pair."""
        if not cues:
            return ()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = conn.execute("SELECT first_cue, second_cue FROM episode_beds WHERE episode_id=?",
                                 (episode_id,)).fetchone()
            if saved and all(cue in cues for cue in saved) and (len(cues) == 1 or saved[0] != saved[1]):
                return tuple(dict.fromkeys(saved))
            history = conn.execute("""SELECT first_cue, second_cue FROM episode_beds
                                      WHERE episode_id != ? ORDER BY rowid DESC LIMIT ?""",
                                   (episode_id, len(cues))).fetchall()
            # Count both halves together, so swapping the two tracks doesn't count as variety.
            # A short history also lets new music join without catching up on lifetime plays.
            recent = {cue for row in history[:max(1, (len(cues) - 3) // 2)] for cue in row}
            plays = Counter(cue for row in history for cue in row)
            pairs = {frozenset(row) for row in history}

            def score(pair: tuple[str, str]) -> tuple[int, bool, int]:
                a, b = pair
                return (int(a in recent) + int(b in recent), frozenset(pair) in pairs, plays[a] + plays[b])

            choices = list(combinations(cues, 2))
            if choices:
                random.shuffle(choices)
                first, second = random.sample(min(choices, key=score), 2)
            else:
                first = second = cues[0]
            conn.execute("""INSERT INTO episode_beds VALUES (?, ?, ?) ON CONFLICT(episode_id)
                            DO UPDATE SET first_cue=excluded.first_cue, second_cue=excluded.second_cue""",
                         (episode_id, first, second))
            return (first, second) if first != second else (first,)

    def background_credits(self, episode_id: str | None = None) -> list[sqlite3.Row]:
        """Look up recorded music choices without reserving new ones."""
        with self._connect() as conn:
            return conn.execute("""
                SELECT e.title, b.first_cue, b.second_cue
                FROM episode_beds b JOIN episodes e USING (episode_id)
                WHERE e.status = 'ready' AND (? IS NULL OR e.episode_id = ?)
                ORDER BY e.rendered_at DESC
            """, (episode_id, episode_id)).fetchall()

    def guest_voices(self, episode_id: str, pools: dict[str, list[str]]) -> dict[str, str]:
        """Keep each episode's cast on retries and rotate through the least recently heard voices."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            saved = dict(conn.execute("SELECT role, voice FROM episode_guest_voices WHERE episode_id=?",
                                      (episode_id,)))
            if set(saved) == set(pools) and all(saved[role] in pool for role, pool in pools.items()):
                return saved
            last_used = dict(conn.execute("SELECT voice, MAX(rowid) FROM episode_guest_voices GROUP BY voice"))
            assigned = {}
            # Cast the most constrained role first, including any fixed returning appraiser.
            for role in sorted(pools, key=lambda role: len(pools[role])):
                choices = [voice for voice in pools[role] if voice not in assigned.values()]
                if not choices:
                    raise ValueError(f"No distinct guest voice available for {role}")
                if saved.get(role) in choices:
                    assigned[role] = saved[role]
                else:
                    oldest = min(last_used.get(voice, 0) for voice in choices)
                    assigned[role] = random.choice([v for v in choices if last_used.get(v, 0) == oldest])
            conn.execute("DELETE FROM episode_guest_voices WHERE episode_id=?", (episode_id,))
            conn.executemany("INSERT INTO episode_guest_voices (episode_id, role, voice) VALUES (?, ?, ?)",
                             [(episode_id, role, voice) for role, voice in assigned.items()])
            return assigned

    def replace_pending_script(self, previous: EpisodeRecord, script: EpisodeScript) -> None:
        """Commit the complete replacement only if the source and its queue state still match."""
        if previous.episode_id != script.episode_id or previous.submitted_by or script.submitted_by:
            raise ValueError("Expected the same non-viewer slot")
        with self._connect() as conn:
            changed = conn.execute("""
                UPDATE episodes SET title=?, item_name=?, asking_price=?, appraised_value=?,
                    final_offer=?, deal_closed=?, script_json=?, status='scripted', error=''
                WHERE episode_id=? AND status='rewrite' AND script_json=? AND video_path='' AND submitted_by=''
            """, (script.title, script.item_name, script.asking_price, script.appraised_value, script.final_offer,
                  int(script.deal_closed), json.dumps(script.to_dict(), ensure_ascii=False),
                  previous.episode_id, previous.script_json)).rowcount
            if changed != 1:
                raise ValueError(f"Script changed while writing: {previous.episode_id}")

    def save_script(self, script: EpisodeScript, *, studio_batch_id: str | None = None) -> EpisodeRecord:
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
            if studio_batch_id is not None:
                conn.execute(
                    "INSERT INTO studio_batch_episodes (batch_id, episode_id) VALUES (?, ?)",
                    (studio_batch_id, script.episode_id),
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
                WHERE status = 'scripted'
                ORDER BY CASE WHEN submitted_by != '' THEN 0 ELSE 1 END, created_at ASC
                LIMIT 1
                """
            ).fetchone()
        return self._row_to_episode(row) if row else None

    def claim_next_scripted_episode(self) -> EpisodeRecord | None:
        """Atomically claim the next scripted episode by marking it 'rendering' in one transaction."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM episodes
                WHERE status = 'scripted'
                ORDER BY CASE WHEN submitted_by != '' THEN 0 ELSE 1 END, created_at ASC
                LIMIT 1
                """
            ).fetchone()
            if not row:
                return None
            ep_id = row["episode_id"]
            conn.execute("UPDATE episodes SET status = 'rendering', error = '' WHERE episode_id = ?", (ep_id,))
            claimed = conn.execute("SELECT * FROM episodes WHERE episode_id = ?", (ep_id,)).fetchone()
            return self._row_to_episode(claimed) if claimed else None

    def advance_channel_state(self, now: float) -> tuple[EpisodeRecord | None, float, EpisodeRecord | None, int]:
        """Advance and return monotonic live TV clock (current_ep, offset_sec, up_next_ep, playlist_count).

        Adding new ready episodes appends them cleanly to the rotation without jumping the currently airing episode!
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                "SELECT * FROM episodes WHERE status = 'ready' AND video_path != '' ORDER BY created_at ASC"
            ).fetchall()
            ready = [self._row_to_episode(r) for r in rows]
            if not ready:
                return None, 0.0, None, 0

            idx_by_id = {ep.episode_id: i for i, ep in enumerate(ready)}
            state = conn.execute("SELECT current_episode_id, started_at FROM channel_state WHERE id = 1").fetchone()
            if state and state["current_episode_id"] in idx_by_id:
                cur_idx = idx_by_id[state["current_episode_id"]]
                started_at = float(state["started_at"])
                if started_at > now:
                    started_at = now
            else:
                cur_idx = 0
                started_at = now

            # Step forward monotonically across finished episodes without modulo discontinuity
            total_cycle = sum(max(5.0, ep.duration_sec or 35.0) for ep in ready)
            elapsed = now - started_at
            if elapsed >= total_cycle and total_cycle > 0:
                cycles = int(elapsed // total_cycle)
                started_at += cycles * total_cycle

            guard = 0
            while guard < len(ready) + 2:
                dur = max(5.0, ready[cur_idx].duration_sec or 35.0)
                if now < started_at + dur:
                    break
                started_at += dur
                cur_idx = (cur_idx + 1) % len(ready)
                guard += 1

            cur = ready[cur_idx]
            nxt = ready[(cur_idx + 1) % len(ready)]
            offset = max(0.0, now - started_at)
            conn.execute(
                """
                INSERT INTO channel_state (id, current_episode_id, started_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    current_episode_id = excluded.current_episode_id,
                    started_at = excluded.started_at
                """,
                (cur.episode_id, started_at),
            )
            return cur, offset, nxt, len(ready)

    def publication_status(self) -> dict[str, dict]:
        with self._connect() as conn:
            # Studio can open an older catalog before the producer has migrated it.
            if self.read_only and not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='episode_publication'"
            ).fetchone():
                return {}
            rows = conn.execute("""SELECT e.episode_id, e.rendered_at, p.published_at, coalesce(p.error,'') AS error
                FROM episodes e LEFT JOIN episode_publication p ON p.episode_id=e.episode_id AND p.revision=e.rendered_at
                WHERE e.status='ready'""")
            return {r["episode_id"]: dict(r) for r in rows}

    def publish_failed(self, pending: dict[str, dict], message: str) -> None:
        with self._connect() as conn:
            conn.executemany("""INSERT INTO episode_publication VALUES (?, ?, NULL, ?)
                ON CONFLICT(episode_id) DO UPDATE SET revision=excluded.revision, published_at=NULL, error=excluded.error
                WHERE episode_publication.published_at IS NULL OR episode_publication.revision < excluded.revision""",
                [(key, value["rendered_at"], message[:500]) for key, value in pending.items() if not value["published_at"]])

    def queue_retirements(self, revisions: dict[str, str]) -> None:
        """Mark selected published cuts for gradual replacement. They remain on air."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for key, revision in revisions.items():
                changed = conn.execute("""
                    INSERT INTO episode_retirement_queue (episode_id, revision)
                    SELECT e.episode_id, e.rendered_at FROM episodes e JOIN episode_publication p USING (episode_id)
                    WHERE e.episode_id=? AND e.status='ready' AND e.rendered_at=? AND p.revision=e.rendered_at
                        AND p.published_at IS NOT NULL
                    ON CONFLICT(episode_id) DO UPDATE SET revision=excluded.revision
                """, (key, revision)).rowcount
                if changed != 1:
                    raise ValueError(f"Not a current published revision: {key}")

    def station_cleanup_due(self) -> bool:
        with self._connect() as conn:
            return conn.execute("""SELECT 1 FROM episode_retirements WHERE removed_at IS NULL
                                AND cleanup_after <= CURRENT_TIMESTAMP LIMIT 1""").fetchone() is not None

    def ready_runtime_sec(self) -> float:
        with self._connect() as conn:
            return conn.execute("SELECT COALESCE(SUM(duration_sec), 0) FROM episodes WHERE status = 'ready'").fetchone()[0]

    def list_episodes(
        self, status: str | None = None, limit: int = 100, *, offset: int = 0, search: str = ""
    ) -> list[EpisodeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM episodes
                WHERE status != 'retired' AND (? IS NULL OR status = ?)
                  AND (? = '' OR instr(lower(title || ' ' || item_name || ' ' || episode_id), lower(?)) > 0)
                ORDER BY CASE WHEN ? = 'ready' THEN COALESCE(julianday(rendered_at), julianday(created_at)) END DESC,
                         created_at DESC, episode_id DESC LIMIT ? OFFSET ?
                """,
                (status, status, search, search, status, limit, offset),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def list_ready_episodes_chronological(self) -> list[EpisodeRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM episodes WHERE status = 'ready' AND video_path != '' ORDER BY created_at ASC"
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def recent_scripts(self, limit: int = 24) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT script_json FROM episodes WHERE status != 'cancelled' ORDER BY rowid DESC LIMIT ?",
                (limit,),
            )
            return [json.loads(row[0]) for row in rows if row[0]]

    def recent_item_names(self, limit: int = 40) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT item_name FROM episodes ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r["item_name"]) for r in rows]

    def count_by_status(self) -> dict[str, int]:
        with self._connect() as conn:
            return episode_status_counts(conn)

    def shop_ledger(self) -> dict[str, Any]:
        """Aggregate cash spent, deals made vs walked, and cursed inventory currently in the shop."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT episode_id, title, item_name, asking_price, appraised_value,
                       final_offer, deal_closed, status, submitted_by, rendered_at,
                       coalesce(json_extract(script_json, '$.deal_type'), 'sale') AS deal_type
                FROM episodes WHERE status = 'ready'
                ORDER BY created_at DESC
                """
            ).fetchall()
        deals_closed = [dict(r) for r in rows if r["deal_closed"]]
        purchases = [r for r in deals_closed if r["deal_type"] == "sale"]
        loans = [r for r in deals_closed if r["deal_type"] == "loan"]
        walk_outs = [dict(r) for r in rows if not r["deal_closed"]]
        total_spent = sum(int(r["final_offer"]) for r in purchases)
        total_asked = sum(int(r["asking_price"]) for r in rows)
        return {
            "total_deals_evaluated": len(rows),
            "deals_closed": len(deals_closed),
            "walk_outs": len(walk_outs),
            "total_cash_spent": total_spent,
            "total_cash_loaned": sum(int(r["final_offer"]) for r in loans),
            "loans_closed": len(loans),
            "total_delusional_asking": total_asked,
            "average_discount_pct": (
                round(100.0 * (1.0 - (total_spent / max(1, sum(int(r["asking_price"]) for r in purchases)))), 1)
                if purchases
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
                for r in purchases[:50]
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
        cleaned_item = " ".join(str(item_name or "").split())
        if len(cleaned_item) < 3:
            raise ValueError("item_name must contain at least 3 non-whitespace characters")
        cleaned_by = " ".join(str(submitted_by or "").split()) or "Walk-In Viewer"
        cleaned_notes = " ".join(str(notes or "").split())
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO submissions (item_name, asking_price, submitted_by, notes, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (cleaned_item, max(1, int(asking_price)), cleaned_by, cleaned_notes, now),
            )
            sub_id = cur.lastrowid
            row = conn.execute("SELECT * FROM submissions WHERE id = ?", (sub_id,)).fetchone()
        assert row is not None
        return self._row_to_submission(row)

    def get_submission(self, submission_id: int) -> SubmissionRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM submissions WHERE id = ?", (submission_id,)).fetchone()
        return self._row_to_submission(row) if row else None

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

    # --- Viewer Deal Votes ---

    def get_votes(self, episode_id: str) -> dict[str, int]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT robbery, fair_deal, call_buddy FROM episode_votes WHERE episode_id = ?",
                (episode_id,),
            ).fetchone()
        if not row:
            return {"robbery": 0, "fair_deal": 0, "call_buddy": 0}
        return {
            "robbery": int(row["robbery"]),
            "fair_deal": int(row["fair_deal"]),
            "call_buddy": int(row["call_buddy"]),
        }

    def add_vote(self, episode_id: str, kind: str) -> dict[str, int]:
        if kind not in ("robbery", "fair_deal", "call_buddy"):
            raise ValueError(f"Unsupported vote kind: {kind!r}")
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO episode_votes (episode_id, robbery, fair_deal, call_buddy) VALUES (?, 0, 0, 0)",
                (episode_id,),
            )
            conn.execute(f"UPDATE episode_votes SET {kind} = {kind} + 1 WHERE episode_id = ?", (episode_id,))
        return self.get_votes(episode_id)
