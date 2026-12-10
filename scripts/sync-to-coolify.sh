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
if [ "${1:-}" = "--prune" ]; then
  PRUNE=1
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
python3 - "$LOCAL_DB" "$DATA_DIR" "$TMP_JSON" "$PRUNE" <<'__EXPORT__'
import json, re, sqlite3, sys
from pathlib import Path

db_path, data_dir, out_json, prune_flag = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "1"
conn = sqlite3.connect(str(db_path), timeout=30)
conn.row_factory = sqlite3.Row

ready_eps = []
for row in conn.execute("SELECT * FROM episodes WHERE status = 'ready' ORDER BY created_at ASC"):
    ep_id = row["episode_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", ep_id):
        continue
    mp4 = Path(row["video_path"]) if row["video_path"] else (data_dir / "episodes" / ep_id / "episode.mp4")
    if not mp4.is_file():
        mp4 = data_dir / "episodes" / ep_id / "episode.mp4"
    if not mp4.is_file():
        continue
    thumb = Path(row["thumbnail_path"]) if row["thumbnail_path"] else (data_dir / "episodes" / ep_id / "thumbnail.jpg")
    if not thumb.is_file():
        thumb = data_dir / "episodes" / ep_id / "thumbnail.jpg"
    d = dict(row)
    d["_local_mp4"] = str(mp4)
    d["_local_mp4_size"] = mp4.stat().st_size
    d["_local_thumb"] = str(thumb) if thumb.is_file() else ""
    d["_local_thumb_size"] = thumb.stat().st_size if thumb.is_file() else 0
    ready_eps.append(d)

handled_subs = [
    dict(row)
    for row in conn.execute(
        "SELECT item_name, asking_price, submitted_by, created_at, status, episode_id "
        "FROM submissions WHERE status != 'pending'"
    )
]

out_json.write_text(json.dumps({"episodes": ready_eps, "handled_submissions": handled_subs, "prune": prune_flag}), encoding="utf-8")
print(f"Found {len(ready_eps)} ready local episode(s).")
__EXPORT__

# 2. Query published revisions and sizes to skip unchanged media, including on re-renders.
REMOTE_SIZES="$(ssh -o BatchMode=yes "$COOLIFY_SSH" "$DOCKER_CMD exec -i '$CID' python3 -" <<'__SIZES__'
import json, sqlite3
from pathlib import Path
root = Path("/data/episodes")
sizes = {}
if root.is_dir():
    for ep_dir in root.iterdir():
        if not ep_dir.is_dir():
            continue
        for fname in ("episode.mp4", "thumbnail.jpg"):
            p = ep_dir / fname
            if p.is_file():
                sizes[f"{ep_dir.name}/{fname}"] = p.stat().st_size
with sqlite3.connect("/data/infinite_pawn.db") as conn:
    revisions = dict(conn.execute("SELECT episode_id, rendered_at FROM episodes WHERE status = 'ready'"))
print(json.dumps({"sizes": sizes, "revisions": revisions}))
__SIZES__
)"

# 3. Upload any missing or updated MP4s and thumbnails
python3 - "$TMP_JSON" "$REMOTE_SIZES" > "$NEEDED_TSV" <<'__NEEDED__'
import json, sys
bundle = json.loads(open(sys.argv[1], encoding="utf-8").read())
remote = json.loads(sys.argv[2] or "{}")
for ep in bundle["episodes"]:
    ep_id = ep["episode_id"]
    revised = remote["revisions"].get(ep_id) != ep.get("rendered_at")
    if revised or remote["sizes"].get(f"{ep_id}/episode.mp4") != ep["_local_mp4_size"]:
        print(f"{ep_id}\tepisode.mp4\t{ep['_local_mp4']}")
    if ep["_local_thumb"] and (revised or remote["sizes"].get(f"{ep_id}/thumbnail.jpg") != ep["_local_thumb_size"]):
        print(f"{ep_id}\tthumbnail.jpg\t{ep['_local_thumb']}")
__NEEDED__

while IFS=$'\t' read -r ep_id rel_name local_path <&3; do
  [ -z "$ep_id" ] && continue
  echo "  -> Uploading ${ep_id}/${rel_name}..."
  ssh -o BatchMode=yes "$COOLIFY_SSH" \
    "$DOCKER_CMD exec -i '$CID' sh -c 'mkdir -p \"/data/episodes/${ep_id}\" && cat > \"/data/episodes/${ep_id}/${rel_name}.tmp\" && mv \"/data/episodes/${ep_id}/${rel_name}.tmp\" \"/data/episodes/${ep_id}/${rel_name}\"'" \
    < "$local_path"
done 3< "$NEEDED_TSV"

# 4. Merge ready episodes into Coolify SQLite DB (preserving votes/channel_state/submissions) & fetch pending viewer submissions
MERGE_PY_B64="$(base64 -w0 <<'__MERGE__'
import json, shutil, sqlite3, sys
from pathlib import Path

payload = json.loads(sys.stdin.read())
conn = sqlite3.connect("/data/infinite_pawn.db", timeout=30)
conn.row_factory = sqlite3.Row
conn.execute("PRAGMA journal_mode=WAL;")

upserted = 0
keep_ids = []
for ep in payload.get("episodes", []):
    ep_id = ep["episode_id"]
    keep_ids.append(ep_id)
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
if payload.get("prune") and keep_ids:
    placeholders = ",".join("?" for _ in keep_ids)
    old_rows = conn.execute(
        f"SELECT episode_id FROM episodes WHERE episode_id NOT IN ({placeholders})",
        keep_ids,
    ).fetchall()
    for r in old_rows:
        old_id = r["episode_id"]
        conn.execute("DELETE FROM episodes WHERE episode_id = ?", (old_id,))
        conn.execute("DELETE FROM episode_votes WHERE episode_id = ?", (old_id,))
        shutil.rmtree(Path("/data/episodes") / old_id, ignore_errors=True)
        pruned += 1
    conn.execute("DELETE FROM channel_state WHERE current_episode_id NOT IN (" + placeholders + ")", keep_ids)

conn.commit()
pending = [dict(r) for r in conn.execute("SELECT * FROM submissions WHERE status = 'pending' ORDER BY id ASC")]
total_ready = conn.execute("SELECT COUNT(*) FROM episodes WHERE status = 'ready'").fetchone()[0]
print(json.dumps({"upserted": upserted, "pruned": pruned, "remote_ready": total_ready, "pending_submissions": pending}))
__MERGE__
)"

ssh -o BatchMode=yes "$COOLIFY_SSH" \
  "$DOCKER_CMD exec -i '$CID' python3 -c \"import base64; exec(base64.b64decode('${MERGE_PY_B64}').decode())\"" \
  < "$TMP_JSON" > "$PULLED_JSON"

# 5. Merge any new pending viewer submissions from Coolify into local DB (deduped)
python3 - "$LOCAL_DB" "$PULLED_JSON" <<'__PULL__'
import json, sqlite3, sys

db_path, pulled_path = sys.argv[1], sys.argv[2]
res = json.loads(open(pulled_path, encoding="utf-8").read())
conn = sqlite3.connect(db_path, timeout=30)
conn.execute("PRAGMA journal_mode=WAL;")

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
print(
    f"==> Coolify sync complete: upserted={res['upserted']} pruned={res.get('pruned', 0)} "
    f"remote_ready={res['remote_ready']} imported_submissions={imported}"
)
__PULL__
