"""Abstract interface for image and talking-video+audio generation backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class MediaBackend(ABC):
    """Generates consistent character/set stills, edited keyframes, and talking video+audio clips."""

    @abstractmethod
    def generate_image(
        self,
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        """Text-to-image generation."""

    @abstractmethod
    def edit_image(
        self,
        reference_images: list[Path],
        prompt: str,
        output_path: Path,
        *,
        width: int,
        height: int,
        seed: int = 0,
    ) -> Path:
        """Multi-reference image composition/edit (image 1 = base canvas/set, image 2..N = characters/items)."""

    @abstractmethod
    def generate_video(
        self,
        prompt: str,
        output_path: Path,
        *,
        first_frame: Path | None = None,
        ref_images: list[Path] | None = None,
        ref_audio: Path | None = None,
        width: int = 864,
        height: int = 480,
        frames: int = 124,
        steps: int = 8,
        seed: int = 0,
    ) -> Path:
        """Generate synchronized video + spoken audio clip."""
