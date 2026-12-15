"""Publish a completed episode directory and keep existing catalog paths valid."""

from contextlib import contextmanager
from datetime import datetime, timezone
import filecmp
import json
import sqlite3
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


class ArchivePending(RuntimeError):
    """The finished render is safe on disk and waiting for the library."""


def write_metadata(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def backup_catalog(database: Path, library: Path) -> None:
    if not library.is_dir():
        raise OSError(f"Archive unavailable: {library}")
    target = library.parent / "catalog"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory(dir=target) as stage:
        local = Path(tmp) / "catalog.sqlite3"
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as src, sqlite3.connect(local) as out:
            src.backup(out)
            if out.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise OSError("Catalog snapshot did not pass integrity check")
        candidate = Path(stage) / local.name
        shutil.copy2(local, candidate)
        if not filecmp.cmp(local, candidate, shallow=False):
            raise OSError("Catalog snapshot transfer failed verification")
        # Seven rotating recovery points plus the stable path used by restores.
        day = datetime.now(timezone.utc).isoweekday()
        slot = Path(stage) / "weekday.sqlite3"
        shutil.copy2(local, slot)
        if not filecmp.cmp(local, slot, shallow=False):
            raise OSError("Daily catalog snapshot failed verification")
        slot.replace(target / f"weekday-{day}.sqlite3")
        candidate.replace(target / "latest.sqlite3")


@contextmanager
def render_workspace(active: Path, *, published: bool, reuse: bool):
    """Build revisions on Scratch and commit the validated video by same-filesystem rename."""
    if not published:
        yield active
        return
    destination = active.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix=".render-", dir=active.parent) as tmp:
        work = Path(tmp) / active.name
        work.mkdir()
        if reuse:
            for folder in ("clips", "keyframes", "refs", "voices"):
                if (destination / folder).is_dir():
                    shutil.copytree(destination / folder, work / folder)
        yield work
        # The compositor has finished and checked both streams. Keep the current MP4
        # available even if this NAS transfer is interrupted or the disk fills up.
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination) as pending:
            candidate = Path(pending) / "episode.mp4"
            shutil.copy2(work / "episode.mp4", candidate)
            if not filecmp.cmp(work / "episode.mp4", candidate, shallow=False):
                raise OSError("Replacement video failed transfer verification")
            subprocess.run(["rsync", "-rltc", "--delay-updates", "--exclude=/episode.mp4", "--",
                            f"{work}/", f"{destination}/"], check=True)
            candidate.replace(destination / "episode.mp4")


def archive_episode(source: Path, library: Path) -> None:
    destination = library / source.name
    if not library.is_absolute() or not library.is_dir():
        raise RuntimeError(f"Episode library is unavailable: {library}")
    if source.is_symlink():
        if source.resolve(strict=True) == destination and (destination / "episode.mp4").is_file():
            return
        raise RuntimeError(f"Unexpected episode link: {source}")
    if library.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(library.resolve()):
        raise ValueError("Working episodes and the archive must be separate directories")
    if not (source / "episode.mp4").is_file():
        raise RuntimeError(f"Missing completed video in {source}")

    # Future assemblies store their edit timing explicitly. Their numbered
    # intermediate cuts can be omitted without affecting a later music remix.
    exclude = []
    if ((source / "composed/timing.json").is_file()
            and (source / "composed/assembled_no_bed.mp4").is_file()
            and (not destination.exists() or (destination / "composed/timing.json").is_file())):
        exclude = ["--exclude=/composed/[0-9][0-9]*.mp4", "--exclude=/composed/concat.txt"]
    # A failed or interrupted transfer leaves the complete working copy in place.
    with tempfile.TemporaryDirectory(prefix=".incoming-", dir=library) as stage:
        candidate = destination
        if not destination.exists():
            candidate = Path(stage) / source.name
            candidate.mkdir()
            subprocess.run(["rsync", "-rlt", *exclude, "--", f"{source}/", f"{candidate}/"], check=True)
        # Dry run compares checksums, links, timestamps, and unexpected files in the destination.
        check = subprocess.run(
            ["rsync", "--dry-run", "--delete", "--checksum", "--itemize-changes", "-rl", *exclude, "--",
             f"{source}/", f"{candidate}/"], capture_output=True, text=True, check=True,
        )
        if check.stdout.strip():
            raise RuntimeError(f"Archive verification failed for {source.name}; working copy retained")
        if candidate != destination:
            candidate.rename(destination)
    # Exchange the directory for a link atomically on Scratch. Open readers keep their inodes.
    # Only the verified local duplicate moves into the temporary directory for removal.
    with tempfile.TemporaryDirectory(prefix=".archived-", dir=source.parent) as holder:
        link = Path(holder) / "library"
        link.symlink_to(destination, target_is_directory=True)
        subprocess.run(["mv", "--exchange", "--no-copy", "-T", "--", str(link), str(source)], check=True)


def _retired_workspace(episodes: Path, library: Path, episode_id: str) -> tuple[Path, list[Path]] | None:
    """Validate the precise archive link and its on-disk episode identity before cleanup."""
    if not re.fullmatch(r"ep_[0-9a-f]{8}", episode_id):
        raise ValueError(f"Unexpected episode ID: {episode_id}")
    if not library.is_absolute() or not library.is_dir() or library.resolve(strict=True) != library:
        raise ArchivePending("Episode library unavailable or redirected")
    link = episodes / episode_id
    folder = library / episode_id
    if link.is_symlink():
        if link.readlink() != folder:
            raise ValueError(f"Archive link changed for {episode_id}")
    elif link.exists() or folder.exists():
        raise ValueError(f"Missing expected archive link for {episode_id}")
    if folder.is_symlink() or folder.is_mount():
        raise ValueError(f"Refusing redirected episode archive: {episode_id}")
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:
        return None  # A retry after the directory was already removed.
    # Only the producer's own artifacts are disposable. Keep script.json until last
    # so a partial removal can still prove which episode the directory belongs to.
    allowed = {"refs", "voices", "clips", "keyframes", "composed", "hls", "episode.mp4",
               "thumbnail.jpg", ".render-started", "render-complete.json", "original-mix.m4a", "script.json"}
    if any(p.name not in allowed or p.is_symlink() or p.is_mount() for p in entries):
        raise ValueError(f"Unexpected contents in archive for {episode_id}")
    if entries and json.loads((folder / "script.json").read_text())["episode_id"] != episode_id:
        raise ValueError(f"Archive identity mismatch for {episode_id}")
    return folder, entries


def remove_retired_workspace(episodes: Path, library: Path, episode_id: str) -> None:
    workspace = _retired_workspace(episodes, library, episode_id)
    if workspace is not None:
        folder, entries = workspace
        marker = folder / "script.json"
        for entry in entries:
            if entry != marker:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
        marker.unlink(missing_ok=True)
        folder.rmdir()
    link = episodes / episode_id
    if link.is_symlink() and link.readlink() == library / episode_id:
        link.unlink()
