"""Shared sampling and split rules for local training data."""

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import TypeVar


T = TypeVar("T")


def episode_key(filename: str) -> str:
    stem = Path(filename).stem.casefold().strip()
    if not stem:
        raise ValueError("Missing training source episode")
    match = re.search(r"s\d+e\d+", stem)
    return match.group() if match else stem


def is_validation(filename: str) -> bool:
    """Hold out roughly one episode in ten, stable across library additions and modalities."""
    return int(sha256(episode_key(filename).encode()).hexdigest(), 16) % 10 == 0


def round_robin(items: Iterable[T], key: Callable[[T], str]) -> Iterator[T]:
    """Take one row from each group per pass, preserving priority within groups."""
    groups = defaultdict(deque)
    for item in items:
        groups[key(item)].append(item)
    active = deque(groups.values())
    while active:
        group = active.popleft()
        yield group.popleft()
        if group:
            active.append(group)


def check_writer_split(train: Path, validation: Path) -> None:
    """Reject stale, incomplete or overlapping files before switching GPU modes."""
    seen = set()
    for held_out, path in [(False, train), (True, validation)]:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        if len(rows) < (1 if held_out else 5):
            raise ValueError(f"Not enough examples in {path}")
        for row in rows:
            if is_validation(row["episode"]) != held_out:
                raise ValueError("Episode assigned to the wrong split. Rebuild with build-writer-sft.")
            if [msg["role"] for msg in row["messages"]] != ["system", "user", "assistant"]:
                raise ValueError(f"Invalid message roles in {path}")
            answer = row["messages"][-1]["content"]
            if held_out and answer in seen:
                raise ValueError("Duplicate answer across training and validation")
            if not held_out:
                seen.add(answer)
