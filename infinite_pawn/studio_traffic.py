"""Read aggregate counts from the station's existing access log for the local Studio."""

from datetime import datetime
import shlex
import subprocess

from .config import Settings


# Summarize on the host. Only counts and timestamps are returned over SSH.
_LOG_SUMMARY = r"""
set -euo pipefail
docker_cmd=(docker)
if sudo -n docker info >/dev/null 2>&1; then docker_cmd=(sudo -n docker); fi
cid=$("${docker_cmd[@]}" ps -q --filter "label=com.docker.compose.project=$1" --filter label=com.docker.compose.service=infinite-pawn)
test -n "$cid"
started=$("${docker_cmd[@]}" inspect --format '{{.State.StartedAt}}' "$cid")
now=$(date +%s)
printf '%s %s\n' "$now" "$started"
"${docker_cmd[@]}" logs --since "$((now - 900))" --until "$now" --timestamps "$cid" 2>&1 |
  awk '/ - "GET \/(\?[^ ]*)? HTTP\/[0-9.]+" (200|304) / { pages++ }
       / - "GET \/live\/stream\.m3u8(\?[^ ]*)? HTTP\/[0-9.]+" (200|304) / { playlists++; last=$1 }
       END { print pages+0, playlists+0, (last ? last : "-") }'
"""


def station_traffic(settings: Settings) -> dict:
    command = shlex.join(["bash", "-s", "--", settings.coolify_app_uuid])
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "--", settings.coolify_ssh, command],
        input=_LOG_SUMMARY, capture_output=True, check=True, text=True, timeout=8,
    )
    now, started, pages, playlists, last = result.stdout.split()
    return {
        "as_of": int(now),
        "since": max(int(now) - 900, int(datetime.fromisoformat(started).timestamp())),
        "page_loads": int(pages),
        "playlist_requests": int(playlists),
        "last_playlist": int(datetime.fromisoformat(last).timestamp()) if last != "-" else None,
    }
