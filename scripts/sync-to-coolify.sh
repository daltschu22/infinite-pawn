#!/usr/bin/env bash
# Reproducible, idempotent two-way sync between a local Infinite Pawn producer
# (`PAWN_DATA_DIR`) and a Coolify-hosted Infinite Pawn web container (`/data`).
#
# What it does:
#   1. Uploads only new/changed `episode.mp4` + `thumbnail.jpg` for ready episodes
#   2. Upserts ready `episodes` rows into Coolify's `/data/infinite_pawn.db`
#      WITHOUT overwriting viewer `episode_votes`, `channel_state`, or `submissions`
#   3. Pulls pending viewer `submissions` from Coolify into the local DB (deduped)
#
# Required env vars (typically set in local gitignored `.env`):
#   PAWN_COOLIFY_SSH       SSH target for Coolify host (e.g. "coolify")
#   PAWN_COOLIFY_APP_UUID  Coolify application UUID
# Optional:
#   PAWN_DATA_DIR          Local data directory (default: ./data)
#
# Usage:
#   ./scripts/sync-to-coolify.sh
#   infinite-pawn sync-coolify

set -euo pipefail

PRUNE=0
CLEANUP=0
ONLY_ID=""
if [ "$#" -eq 2 ] && [ "$1" = "--episode" ]; then
  [[ "$2" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
  ONLY_ID="$2"
  shift 2
elif [ "$#" -eq 1 ] && [ "$1" = "--cleanup" ]; then
  CLEANUP=1
  shift
elif [ "${1:-}" = "--prune" ]; then
  PRUNE=1
  shift
elif [ "$#" -gt 0 ]; then
  echo "Usage: $0 [--episode episode_id | --prune [episode_id ...] | --cleanup]" >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$ROOT_DIR/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

DATA_DIR="${PAWN_DATA_DIR:-$ROOT_DIR/data}"
if [[ "$DATA_DIR" != /* ]]; then
  DATA_DIR="$ROOT_DIR/$DATA_DIR"
fi
LOCAL_DB="$DATA_DIR/infinite_pawn.db"
COOLIFY_SSH="${PAWN_COOLIFY_SSH:-}"
APP_UUID="${PAWN_COOLIFY_APP_UUID:-}"

if [ -z "$COOLIFY_SSH" ] || [ -z "$APP_UUID" ]; then
  echo "ERROR: PAWN_COOLIFY_SSH and PAWN_COOLIFY_APP_UUID must be set (in env or .env)." >&2
  exit 1
fi
if [ ! -f "$LOCAL_DB" ]; then
  echo "ERROR: Local SQLite DB not found at $LOCAL_DB" >&2
  exit 1
fi

exec 9>"$DATA_DIR/publish.lock"
flock -w 120 9 || exit 1

DOCKER_CMD="$(ssh -o BatchMode=yes "$COOLIFY_SSH" 'if sudo -n docker info >/dev/null 2>&1; then echo "sudo -n docker"; else echo "docker"; fi')"
CID="$(ssh -o BatchMode=yes "$COOLIFY_SSH" "$DOCKER_CMD ps --filter name=${APP_UUID} --format '{{.Names}}' | head -n 1")"
if [ -z "$CID" ]; then
  echo "ERROR: No running container matching ${APP_UUID} found on ${COOLIFY_SSH}." >&2
  exit 1
fi
echo "==> Syncing Infinite Pawn with ${COOLIFY_SSH} container ${CID}..."

TMP_JSON="$(mktemp)"
PULLED_JSON="$(mktemp)"
NEEDED_TSV="$(mktemp)"
trap 'rm -f "$TMP_JSON" "$PULLED_JSON" "$NEEDED_TSV"' EXIT

# 1. Export ready local episodes + local scripted submissions list
PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" CLEANUP="$CLEANUP" ONLY_ID="$ONLY_ID" python3 -B - "$LOCAL_DB" "$DATA_DIR" "$TMP_JSON" "$PRUNE" "$@" <<'__EXPORT__'
import json, os, re, sqlite3, sys
from pathlib import Path

from infinite_pawn.db import Store

db_path, data_dir, out_json, prune_flag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "1"
Store(db_path)  # Apply catalog migrations for direct shell invocations too.
conn = sqlite3.connect(str(db_path), timeout=30)
conn.row_factory = sqlite3.Row

ready_eps = []
target = os.environ["ONLY_ID"]
cleanup = os.environ["CLEANUP"] == "1"
# Only explicitly selected, still-published versions may leave the lineup.
replaceable = dict(conn.execute("""SELECT e.episode_id, e.rendered_at FROM episodes e
    JOIN episode_retirement_queue q ON q.episode_id=e.episode_id AND q.revision=e.rendered_at
    JOIN episode_publication p ON p.episode_id=e.episode_id AND p.revision=e.rendered_at
    WHERE e.status='ready' AND p.published_at IS NOT NULL"""))
due = dict(conn.execute("""SELECT r.episode_id, r.revision FROM episode_retirements r
    JOIN episodes e ON e.episode_id=r.episode_id AND e.rendered_at=r.revision
    WHERE e.status='retired' AND r.removed_at IS NULL AND r.cleanup_after<=CURRENT_TIMESTAMP"""))
query = """SELECT e.*, p.published_at IS NOT NULL AS _published FROM episodes e
    LEFT JOIN episode_publication p USING (episode_id)
    WHERE e.status='ready' AND (? = '' OR e.episode_id = ?) ORDER BY e.created_at ASC"""
for row in (() if cleanup else conn.execute(query, (target, target))):
    ep_id = row["episode_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", ep_id):
        raise SystemExit("Invalid episode ID in catalog")
    mp4 = Path(row["video_path"]) if row["video_path"] else (data_dir / "episodes" / ep_id / "episode.mp4")
    if not mp4.is_file():
        mp4 = data_dir / "episodes" / ep_id / "episode.mp4"
    if not mp4.is_file() or not mp4.stat().st_size:
        raise SystemExit(f"Ready media unavailable: {ep_id}; sync stopped")
    with mp4.open("rb") as stream:
        if not stream.read(1):
            raise SystemExit(f"Unreadable ready episode: {ep_id}")
    thumb = Path(row["thumbnail_path"]) if row["thumbnail_path"] else (data_dir / "episodes" / ep_id / "thumbnail.jpg")
    if not thumb.is_file():
        thumb = data_dir / "episodes" / ep_id / "thumbnail.jpg"
    d = dict(row)
    d["_local_mp4"] = str(mp4)
    d["_local_mp4_size"] = mp4.stat().st_size
    d["_local_thumb"] = str(thumb) if thumb.is_file() else ""
    d["_local_thumb_size"] = thumb.stat().st_size if thumb.is_file() else 0
    ready_eps.append(d)

if target and not ready_eps:
    raise SystemExit("Requested episode is no longer ready")
handled_subs = [] if target or cleanup else [
    dict(row)
    for row in conn.execute(
        "SELECT item_name, asking_price, submitted_by, created_at, status, episode_id "
        "FROM submissions WHERE status != 'pending'"
    )
]

out_json.write_text(json.dumps({
    "episodes": ready_eps, "handled_submissions": handled_subs, "prune": prune_flag,
    "withdraw": sys.argv[5:], "replaceable": replaceable, "due": due,
    "local_ids": [r[0] for r in conn.execute("SELECT episode_id FROM episodes")] if prune_flag else [],
}), encoding="utf-8")
print(f"Found {len(ready_eps)} ready local episode(s).")
__EXPORT__

# 2. Query published revisions and sizes to skip unchanged media, including on re-renders.
REMOTE_SIZES="$(ssh -o BatchMode=yes "$COOLIFY_SSH" "$DOCKER_CMD exec -i '$CID' python3 - '$ONLY_ID'" <<'__SIZES__'
import json, sqlite3, sys
from pathlib import Path
target = sys.argv[1]
root = Path("/data/episodes")
sizes = {}
if root.is_dir():
    for ep_dir in ([root / target] if target else root.iterdir()):
        if not ep_dir.is_dir():
            continue
        for fname in ("episode.mp4", "thumbnail.jpg"):
            p = ep_dir / fname
            if p.is_file():
                sizes[f"{ep_dir.name}/{fname}"] = p.stat().st_size
with sqlite3.connect("/data/infinite_pawn.db") as conn:
    revisions = dict(conn.execute("SELECT episode_id, rendered_at FROM episodes WHERE status = 'ready' AND (? = '' OR episode_id = ?)", (target, target)))
print(json.dumps({"sizes": sizes, "revisions": revisions}))
__SIZES__
)"

if [ "$PRUNE" = 1 ]; then
  python3 - "$TMP_JSON" "$REMOTE_SIZES" <<'__PREVIEW__'
import json, sys
payload = json.load(open(sys.argv[1]))
remote = json.loads(sys.argv[2])["revisions"]
candidates = set(remote) - set(payload["local_ids"])
print("Ready on Coolify only:", ", ".join(sorted(candidates)) or "(none)")
requested = set(payload["withdraw"])
if requested - candidates:
    raise SystemExit("Refusing to withdraw IDs outside the preview")
print("Selected for withdrawal:", ", ".join(sorted(requested)) or "(preview only)")
__PREVIEW__
  [ "$#" -gt 0 ] || exit 0
fi

# 3. Upload any missing or updated MP4s and thumbnails
python3 - "$TMP_JSON" "$REMOTE_SIZES" > "$NEEDED_TSV" <<'__NEEDED__'
import json, sys
bundle = json.loads(open(sys.argv[1], encoding="utf-8").read())
remote = json.loads(sys.argv[2] or "{}")
for ep in bundle["episodes"]:
    ep_id = ep["episode_id"]
    revised = remote["revisions"].get(ep_id) != ep.get("rendered_at")
    if revised or remote["sizes"].get(f"{ep_id}/episode.mp4") != ep["_local_mp4_size"]:
        print(f"{ep_id}\tepisode.mp4\t{ep['_local_mp4_size']}\t{ep['_local_mp4']}")
    if ep["_local_thumb"] and (revised or remote["sizes"].get(f"{ep_id}/thumbnail.jpg") != ep["_local_thumb_size"]):
        print(f"{ep_id}\tthumbnail.jpg\t{ep['_local_thumb_size']}\t{ep['_local_thumb']}")
__NEEDED__

while IFS=$'\t' read -r ep_id rel_name byte_count local_path <&3; do
  [ -z "$ep_id" ] && continue
  echo "  -> Uploading ${ep_id}/${rel_name}..."
  ssh -o BatchMode=yes "$COOLIFY_SSH" \
    "$DOCKER_CMD exec -i '$CID' sh -c 'mkdir -p \"/data/episodes/${ep_id}\" && cat > \"/data/episodes/${ep_id}/${rel_name}.tmp\" && test \"\$(wc -c < /data/episodes/${ep_id}/${rel_name}.tmp)\" -eq ${byte_count} && mv \"/data/episodes/${ep_id}/${rel_name}.tmp\" \"/data/episodes/${ep_id}/${rel_name}\"'" \
    < "$local_path"
done 3< "$NEEDED_TSV"

# 4. Merge ready episodes into Coolify SQLite DB (preserving votes/channel_state/submissions) & fetch pending viewer submissions
MERGE_PY_B64="$({ cat "$ROOT_DIR/scripts/station-retention.py"; cat <<'__MERGE__'
import sqlite3, sys

payload = json.loads(sys.stdin.read())
conn = sqlite3.connect("/data/infinite_pawn.db", timeout=30)
conn.row_factory = sqlite3.Row
conn.execute("PRAGMA journal_mode=WAL;")

root = Path("/data/episodes")
new = prepare_replacements(conn, payload, root)
conn.execute("BEGIN IMMEDIATE")
upserted = 0
for ep in payload.get("episodes", []):
    ep_id = ep["episode_id"]
    if conn.execute("SELECT 1 FROM episodes WHERE episode_id=? AND status='retired'", (ep_id,)).fetchone():
        continue
    conn.execute(
        """
        INSERT INTO episodes (
            episode_id, title, item_name, asking_price, appraised_value,
            final_offer, deal_closed, status, script_json, video_path,
            thumbnail_path, duration_sec, submitted_by, error, created_at, rendered_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?, ?, '', ?, ?)
        ON CONFLICT(episode_id) DO UPDATE SET
            title=excluded.title,
            item_name=excluded.item_name,
            asking_price=excluded.asking_price,
            appraised_value=excluded.appraised_value,
            final_offer=excluded.final_offer,
            deal_closed=excluded.deal_closed,
            status='ready',
            script_json=excluded.script_json,
            video_path=excluded.video_path,
            thumbnail_path=excluded.thumbnail_path,
            duration_sec=excluded.duration_sec,
            submitted_by=excluded.submitted_by,
            error='',
            rendered_at=excluded.rendered_at
        """,
        (
            ep_id,
            ep["title"],
            ep["item_name"],
            int(ep["asking_price"]),
            int(ep["appraised_value"]),
            int(ep["final_offer"]),
            int(ep["deal_closed"]),
            ep["script_json"],
            f"/data/episodes/{ep_id}/episode.mp4",
            f"/data/episodes/{ep_id}/thumbnail.jpg" if ep.get("_local_thumb") else "",
            float(ep["duration_sec"]),
            ep.get("submitted_by", ""),
            ep["created_at"],
            ep.get("rendered_at", ""),
        ),
    )
    upserted += 1

for sub in payload.get("handled_submissions", []):
    conn.execute(
        """
        UPDATE submissions
        SET status = ?, episode_id = ?
        WHERE status = 'pending'
          AND item_name = ?
          AND asking_price = ?
          AND submitted_by = ?
          AND created_at = ?
        """,
        (
            sub["status"],
            sub["episode_id"],
            sub["item_name"],
            int(sub["asking_price"]),
            sub["submitted_by"],
            sub["created_at"],
        ),
    )

pruned = 0
for old_id in payload.get("withdraw", []):
    if old_id in payload["local_ids"]:
        raise SystemExit("Refusing to withdraw a local episode")
    pruned += conn.execute("UPDATE episodes SET status = 'withdrawn' WHERE episode_id = ? AND status = 'ready'", (old_id,)).rowcount

retired = rotate(conn, payload, new)
conn.commit()
removed = remove_expired(conn, root, payload["due"])
pending = [dict(r) for r in conn.execute("SELECT * FROM submissions WHERE status = 'pending' ORDER BY id ASC")]
total_ready = conn.execute("SELECT COUNT(*) FROM episodes WHERE status = 'ready'").fetchone()[0]
print(json.dumps({"upserted": upserted, "pruned": pruned, "remote_ready": total_ready, "pending_submissions": pending,
                  "retired": retired, "removed": removed}))
__MERGE__
} | base64 -w0)"

ssh -o BatchMode=yes "$COOLIFY_SSH" \
  "$DOCKER_CMD exec -i '$CID' python3 -c \"import base64; exec(base64.b64decode('${MERGE_PY_B64}').decode())\"" \
  < "$TMP_JSON" > "$PULLED_JSON"

# 5. Merge any new pending viewer submissions from Coolify into local DB (deduped)
python3 -B - "$LOCAL_DB" "$PULLED_JSON" "$TMP_JSON" "$ROOT_DIR" <<'__PULL__'
import json, os, sqlite3, sys
from pathlib import Path

db_path, pulled_path, sent_path, root_dir = sys.argv[1:]
sent = json.loads(Path(sent_path).read_text())
res = json.loads(open(pulled_path, encoding="utf-8").read())
conn = sqlite3.connect(db_path, timeout=30)
conn.execute("PRAGMA journal_mode=WAL;")

conn.execute("CREATE TABLE IF NOT EXISTS episode_publication (episode_id TEXT PRIMARY KEY, revision TEXT NOT NULL, published_at TEXT, error TEXT NOT NULL DEFAULT '')")
for ep in sent["episodes"]:
    conn.execute("""INSERT INTO episode_publication VALUES (?, ?, CURRENT_TIMESTAMP, '')
                    ON CONFLICT(episode_id) DO UPDATE SET revision=excluded.revision,
                    published_at=excluded.published_at, error='' WHERE episode_publication.revision != excluded.revision
                    OR episode_publication.published_at IS NULL""", (ep["episode_id"], ep["rendered_at"]))

for key, revision in res["retired"].items():
    if sent["replaceable"].get(key) != revision:
        raise ValueError(f"Unexpected retirement acknowledgement for {key}")
    if conn.execute("""UPDATE episodes SET status='retired' WHERE episode_id=?
                     AND status='ready' AND rendered_at=?""", (key, revision)).rowcount:
        conn.execute("""INSERT OR IGNORE INTO episode_retirements(episode_id, revision)
                        VALUES (?, ?)""", (key, revision))
        conn.execute("DELETE FROM episode_retirement_queue WHERE episode_id=? AND revision=?", (key, revision))
        print(f"Retired {key} from the active lineup")

imported = 0
for sub in res.get("pending_submissions", []):
    exists = conn.execute(
        """
        SELECT 1 FROM submissions
        WHERE item_name = ? AND asking_price = ? AND submitted_by = ? AND created_at = ?
        LIMIT 1
        """,
        (sub["item_name"], int(sub["asking_price"]), sub["submitted_by"], sub["created_at"]),
    ).fetchone()
    if exists:
        continue
    conn.execute(
        """
        INSERT INTO submissions (item_name, asking_price, submitted_by, notes, status, episode_id, created_at)
        VALUES (?, ?, ?, ?, 'pending', '', ?)
        """,
        (
            sub["item_name"],
            int(sub["asking_price"]),
            sub["submitted_by"],
            sub.get("notes", ""),
            sub["created_at"],
        ),
    )
    imported += 1

conn.commit()

# Record the publish acknowledgement before NAS work. A failed cleanup remains
# eligible for the next timer tick and cannot cause another title to be retired.
for key in res["removed"]:
    revision = sent["due"][key]
    row = conn.execute("""SELECT e.video_path FROM episodes e JOIN episode_retirements r USING (episode_id)
        WHERE e.episode_id=? AND e.status='retired' AND e.rendered_at=? AND r.revision=e.rendered_at
        AND r.removed_at IS NULL AND r.cleanup_after<=CURRENT_TIMESTAMP""", (key, revision)).fetchone()
    if not row:
        continue
    with conn:
        if os.environ.get("PAWN_DELETE_RETIRED_ARCHIVES") == "1":
            sys.path.insert(0, root_dir)
            from infinite_pawn.media_library import remove_retired_workspace
            episodes = Path(db_path).parent / "episodes"
            if Path(row[0]) != episodes / key / "episode.mp4":
                raise ValueError(f"Unexpected catalog video path for {key}")
            remove_retired_workspace(episodes, Path(os.environ["PAWN_LIBRARY_DIR"]), key)
            conn.execute("UPDATE episodes SET video_path='', thumbnail_path='' WHERE episode_id=? AND status='retired'", (key,))
        conn.execute("UPDATE episode_retirements SET removed_at=CURRENT_TIMESTAMP WHERE episode_id=?", (key,))
print(
    f"==> Coolify sync complete: upserted={res['upserted']} pruned={res.get('pruned', 0)} "
    f"remote_ready={res['remote_ready']} imported_submissions={imported}"
)
__PULL__
