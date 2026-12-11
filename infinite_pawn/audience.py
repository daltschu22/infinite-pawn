"""First-party estimates of browsers opening and playing the public station."""

from contextlib import closing
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess
import time

from .config import Settings
from .media_library import write_metadata

WEEK = 7 * 86400


class PlayerAudience:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "audience.sqlite3"
        self.next_prune = 0
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS presence (
                slot INTEGER PRIMARY KEY CHECK (slot BETWEEN 0 AND 1048575),
                seen INTEGER NOT NULL, played INTEGER NOT NULL)""")
            db.execute("CREATE TABLE IF NOT EXISTS collection (id INTEGER PRIMARY KEY, started INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO collection VALUES (1, ?)", (int(time.time()),))

    def observe(self, slot: int, playing: bool) -> None:
        now = int(time.time())
        with closing(sqlite3.connect(self.path, timeout=1)) as db, db:
            if now >= self.next_prune:
                db.execute("DELETE FROM presence WHERE seen < ?", (now - WEEK,))
                self.next_prune = now + 3600
            db.execute("""INSERT INTO presence VALUES (?, ?, ?)
                ON CONFLICT(slot) DO UPDATE SET seen=max(seen, excluded.seen), played=max(played, excluded.played)
                WHERE excluded.seen >= seen + 10 OR excluded.played >= played + 10""",
                (slot, now, now if playing else 0))


def station_totals(data_dir: Path) -> dict[str, int]:
    now = int(time.time())
    path = (data_dir / "audience.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        started, = db.execute("SELECT started FROM collection WHERE id=1").fetchone()
        watching, day, week = db.execute("""SELECT count(CASE WHEN played > ? THEN 1 END),
            count(CASE WHEN seen > ? THEN 1 END), count(*) FROM presence WHERE seen > ?""",
            (now - 90, now - 86400, now - WEEK)).fetchone()
    return {"as_of": now, "started": started, "watching": watching, "day": day, "week": week}


def pull_station_totals(settings: Settings) -> None:
    # Use the publisher's private SSH connection; the public web app serves no reports.
    project = shlex.quote("label=com.docker.compose.project=" + settings.coolify_app_uuid)
    command = f"""set -eu
docker_cmd=docker
if sudo -n docker info >/dev/null 2>&1; then docker_cmd='sudo -n docker'; fi
cid=$($docker_cmd ps -q --filter {project} --filter label=com.docker.compose.service=infinite-pawn)
test -n "$cid"
exec $docker_cmd exec "$cid" python -m infinite_pawn.audience"""
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "--",
                             settings.coolify_ssh, command], timeout=12, check=True, text=True, capture_output=True)
    totals = json.loads(result.stdout)
    fields = ("as_of", "started", "watching", "day", "week")
    if not isinstance(totals, dict) or any(type(totals.get(k)) is not int or totals[k] < 0 for k in fields):
        raise ValueError("Invalid station visitor totals")
    write_metadata(settings.data_dir / "audience-summary.json", {k: totals[k] for k in fields})


def studio_totals(data_dir: Path) -> dict | None:
    try:
        return json.loads((data_dir / "audience-summary.json").read_text())
    except (OSError, ValueError):
        return None


if __name__ == "__main__":
    print(json.dumps(station_totals(Settings.from_env().data_dir)))
