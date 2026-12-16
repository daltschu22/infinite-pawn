"""Shared edit clock for writing, rendering and assembling Ref2VA episodes."""

from .config import Settings, nearest_valid_frames
from .dialogue import spoken_words
from .media_checks import FPS
from .models import EpisodeScript


BUMPER_FRAMES = round(2.6 * FPS)
CARD_FRAMES = 3 * FPS
MIN_SHOT_FRAMES = 90


def uses_ref2va(settings: Settings) -> bool:
    return settings.video_mode in ("ref2va_turbo", "ref2va_full") or (
        settings.video_backend == "comfyui" and settings.video_mode not in ("infinitetalk", "infinitetalk_multi", "ltx25")
    )


def frames_for_dialogue_ref2va(dialogue: str, *, min_frames: int = MIN_SHOT_FRAMES, max_frames: int = 243) -> int:
    """Match the original Ref2VA shot length on the 17n+5 frame grid."""
    words = max(4, spoken_words(dialogue))
    est_sec = max(3.6, min(9.8, (words / 3.25) + 0.35))
    wanted = max(min_frames, min(max_frames, round(est_sec * FPS)))
    return nearest_valid_frames(wanted)


def planned_frames(script: EpisodeScript) -> int:
    """Estimate the master from final dialogue, including the optional trivia insert."""
    card = CARD_FRAMES if script.history_facts and len(script.shots) >= 2 else 0
    return BUMPER_FRAMES + card + sum(frames_for_dialogue_ref2va(s.dialogue) for s in script.shots)
