"""Mix a catalog by age while keeping a round repeatable from its seed."""

import hashlib
from itertools import zip_longest


def mixed_episode_ids(oldest_first: list[str], seed: int) -> list[str]:
    def shuffle_key(episode_id: str) -> bytes:
        return hashlib.blake2s(f"{seed}:{episode_id}".encode(), digest_size=16).digest()

    half = len(oldest_first) // 2
    older = sorted(oldest_first[:half], key=shuffle_key)
    newer = sorted(oldest_first[half:], key=shuffle_key)
    return [episode for pair in zip_longest(newer, older) for episode in pair if episode is not None]
