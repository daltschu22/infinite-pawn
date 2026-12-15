"""Executed inside the station by sync-to-coolify.sh, alongside its catalog merge."""

import json
from pathlib import Path
import re
import shutil


def prepare_replacements(conn, payload, root):
    """Prepare playable segments before adding new titles or touching the old ones."""
    if not payload["limit"]:
        return []
    from infinite_pawn.broadcaster import ensure_hls_segments

    published = dict(conn.execute("SELECT episode_id, status FROM episodes"))
    new = []
    for ep in payload["episodes"]:
        key = ep["episode_id"]
        if published.get(key) == "retired":
            # The prior merge committed but its acknowledgement may have been lost.
            continue
        if key not in published:
            folder = root / key
            video = folder / "episode.mp4"
            if (not re.fullmatch(r"ep_[a-zA-Z0-9]+", key) or folder.is_symlink()
                    or video.is_symlink() or video.stat().st_size != ep["_local_mp4_size"]
                    or not ensure_hls_segments(video, folder / "hls")):
                raise ValueError(f"Replacement is not playable: {key}")
            new.append(key)
    return new


def rotate(conn, payload, new):
    """Retire at most one acknowledged previous episode per new ID in this transaction."""
    if not payload["limit"]:
        return {}
    known = payload["published"]
    current = conn.execute("""
        SELECT episode_id, rendered_at FROM episodes WHERE status='ready'
        ORDER BY coalesce(julianday(rendered_at), julianday(created_at)), episode_id
    """).fetchall()
    count = min(len(new), max(0, len(current) - payload["limit"]))
    victims = [(key, rev) for key, rev in current if key not in new][:count]
    for key, rev in victims:
        if known.get(key) != rev:
            raise ValueError(f"Oldest episode does not match producer catalog: {key}")
        conn.execute("UPDATE episodes SET status='retired' WHERE episode_id=?", (key,))
    # Also replay retirements when a previous acknowledgement was lost.
    return {key: rev for key, rev in conn.execute(
        "SELECT episode_id, rendered_at FROM episodes WHERE status='retired'"
    ) if known.get(key) == rev}


def remove_expired(conn, root, due):
    """Remove only retired station copies after a grace period and a live clock check."""
    if not due:
        return []
    clock = json.loads((root.parent / "broadcast-state.json").read_text())
    protected = {seg["episode_id"] for seg in clock["segments"]}
    protected.add(clock.get("up_next_id"))
    removed = []
    for key, rev in due.items():
        if key in protected or not re.fullmatch(r"ep_[a-zA-Z0-9]+", key):
            continue
        if not conn.execute("SELECT 1 FROM episodes WHERE episode_id=? AND status='retired' AND rendered_at=?",
                            (key, rev)).fetchone():
            continue
        folder = root / key
        if folder.is_symlink() or (folder / "hls").is_symlink():
            raise ValueError(f"Refusing unexpected station media link: {key}")
        if (folder / "hls").is_dir():
            shutil.rmtree(folder / "hls")
        for name in ("episode.mp4", "thumbnail.jpg"):
            (folder / name).unlink(missing_ok=True)
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
        removed.append(key)
    return removed
