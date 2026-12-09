"""Video and image generation backend factory."""

from __future__ import annotations

from ..config import Settings
from .base import MediaBackend
from .comfyui import ComfyUIBackend
from .spark_studio import SparkStudioBackend


def create_backend(settings: Settings) -> MediaBackend:
    kind = settings.video_backend.lower()
    if kind in ("spark_studio", "spark", "studio", "fasth3"):
        return SparkStudioBackend(settings)
    if kind in ("comfyui", "comfy", "ref2va"):
        return ComfyUIBackend(settings)
    raise ValueError(f"Unsupported PAWN_VIDEO_BACKEND: {settings.video_backend!r}")


__all__ = ["MediaBackend", "SparkStudioBackend", "ComfyUIBackend", "create_backend"]
