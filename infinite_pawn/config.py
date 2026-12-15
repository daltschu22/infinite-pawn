"""Configuration loader for Infinite Pawn."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = PACKAGE_DIR.parent


def _default_bible_path() -> Path:
    for cand in (
        Path.cwd() / "bible" / "show.yaml",
        ROOT_DIR / "bible" / "show.yaml",
        PACKAGE_DIR / "bible" / "show.yaml",
    ):
        if cand.is_file():
            return cand
    return PACKAGE_DIR / "bible" / "show.yaml"


def _default_web_dir() -> Path:
    for cand in (
        Path.cwd() / "web",
        ROOT_DIR / "web",
        PACKAGE_DIR / "web",
    ):
        if cand.is_dir():
            return cand
    return PACKAGE_DIR / "web"


def _default_base_dir() -> Path:
    return ROOT_DIR if (ROOT_DIR / "pyproject.toml").is_file() else Path.cwd()


def load_dotenv(path: Path | None = None) -> None:
    """Populate os.environ from a local .env file without overriding existing vars."""
    candidates = [path] if path else [Path.cwd() / ".env", ROOT_DIR / ".env"]
    env_path = next((p for p in candidates if p and p.is_file()), None)
    if env_path is None:
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def nearest_valid_frames(frames: int) -> int:
    """MiniMax H3 / FastH3 requires frame counts of the form 17n + 5 (e.g. 73, 90, 124, 158, 192)."""
    n = max(2, round((frames - 5) / 17))
    return 17 * n + 5


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: _default_base_dir() / "data")
    bible_path: Path = field(default_factory=_default_bible_path)
    web_dir: Path = field(default_factory=_default_web_dir)

    library_dir: Path | None = None

    # The scriptwriter can run remotely while dataset preparation stays local.
    writer_provider: str = "openai"
    llm_url: str = "http://localhost:8000/v1"
    llm_model: str = "spark"
    llm_api_key: str = field(default="", repr=False)
    writer_lora: str = ""  # Optional managed Qwen3-14B script adapter, without the .gguf suffix
    episode_length: str = "full"  # full (2-2.5 min, 15-18 shots) | short (30-85s, 4-10 shots) | mixed

    # Video/image backend ("spark_studio" or "comfyui")
    video_backend: str = "spark_studio"
    image_model: str = "flux3k-fast"  # flux3k-fast | flux3k-full | qwen
    video_mode: str = "ref2va_turbo"  # fasth3 | ref2va_turbo | ref2va_full
    voice_engine: str = "drama3"  # Separate speech synthesis for audio-driven backends
    cast_audio_refine: bool = False
    video_lora: str = ""  # optional LoRA spec e.g. /path/to/pawn_stars_v1.safetensors:0.85
    lora_trigger: str = ""  # optional trigger word e.g. pawnstars_tv

    # spark_studio settings
    spark_ssh: str = ""
    spark_studio_app: str = "/opt/imagination-studio/app"
    spark_studio_env: str = "/etc/default/spark-studio"
    spark_studio_python: str = "/opt/imagination-studio/runtime/venv/bin/python"
    spark_remote_tmp: str = "/tmp/infinite-pawn-work"

    # Generic ComfyUI HTTP settings
    comfy_url: str = "http://localhost:8188"

    # Optional Spark Mode Switcher
    spark_mode_url: str = ""
    spark_auto_switch: bool = False
    spark_llm_mode: str = "qwen4_fp8"
    spark_video_mode: str = "studio"

    # Video parameters
    video_width: int = 864
    video_height: int = 480
    video_frames: int = 124
    video_steps: int = 8

    # Server
    host: str = "0.0.0.0"
    port: int = 8095
    enable_iptv: bool = False
    enable_vod: bool = False
    enable_submissions: bool = False
    enable_legacy_api: bool = False

    # Optional Coolify live-broadcast publisher
    coolify_ssh: str = ""
    coolify_app_uuid: str = ""
    coolify_auto_sync: bool = False
    active_episodes: int = 0

    @property
    def db_path(self) -> Path:
        return self.data_dir / "infinite_pawn.db"

    @property
    def bible_assets_dir(self) -> Path:
        return self.data_dir / "bible"

    @property
    def episodes_dir(self) -> Path:
        return self.data_dir / "episodes"

    @property
    def audio_fx_dir(self) -> Path:
        return self.data_dir / "audio_fx"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.bible_assets_dir.mkdir(parents=True, exist_ok=True)
        (self.bible_assets_dir / "sets").mkdir(parents=True, exist_ok=True)
        (self.bible_assets_dir / "cast").mkdir(parents=True, exist_ok=True)
        self.episodes_dir.mkdir(parents=True, exist_ok=True)
        self.audio_fx_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, dotenv_path: Path | None = None) -> "Settings":
        load_dotenv(dotenv_path)
        data_raw = os.environ.get("PAWN_DATA_DIR", "./data")
        data_dir = Path(data_raw)
        if not data_dir.is_absolute():
            data_dir = (_default_base_dir() / data_dir).resolve()

        bible_raw = os.environ.get("PAWN_BIBLE_PATH")
        bible_path = Path(bible_raw) if bible_raw else _default_bible_path()

        width = (_env_int("PAWN_VIDEO_WIDTH", 864) // 32) * 32
        height = (_env_int("PAWN_VIDEO_HEIGHT", 480) // 32) * 32
        frames = nearest_valid_frames(_env_int("PAWN_VIDEO_FRAMES", 124))

        # Existing installations with a configured endpoint or adapter stay local until opted in.
        legacy = os.environ.get("PAWN_WRITER_LORA") or os.environ.get("PAWN_LLM_URL")
        provider = os.environ.get("PAWN_WRITER_PROVIDER", "local" if legacy else "openai").strip().lower()
        return cls(
            data_dir=data_dir,
            library_dir=Path(os.environ["PAWN_LIBRARY_DIR"]) if os.environ.get("PAWN_LIBRARY_DIR") else None,
            bible_path=bible_path,
            writer_provider=provider,
            llm_url=os.environ.get("PAWN_LLM_URL", "http://localhost:8000/v1").rstrip("/"),
            llm_model=os.environ.get("PAWN_LLM_MODEL", "spark"),
            llm_api_key=os.environ.get("PAWN_LLM_API_KEY", ""),
            writer_lora=os.environ.get("PAWN_WRITER_LORA", "").strip(),
            episode_length=os.environ.get("PAWN_EPISODE_LENGTH", "full").strip().lower(),
            video_backend=os.environ.get("PAWN_VIDEO_BACKEND", "spark_studio").strip().lower(),
            image_model=os.environ.get("PAWN_IMAGE_MODEL", "flux3k-fast").strip().lower(),
            video_mode=os.environ.get("PAWN_VIDEO_MODE", "ref2va_turbo").strip().lower(),
            voice_engine=os.environ.get("PAWN_VOICE_ENGINE", "drama3").strip().lower(),
            cast_audio_refine=_env_bool("PAWN_CAST_AUDIO_REFINE"),
            video_lora=os.environ.get("PAWN_VIDEO_LORA", "").strip(),
            lora_trigger=os.environ.get("PAWN_LORA_TRIGGER", "").strip(),
            spark_ssh=os.environ.get("PAWN_SPARK_SSH", "").strip(),
            spark_studio_app=os.environ.get("PAWN_SPARK_STUDIO_APP", "/opt/imagination-studio/app"),
            spark_studio_env=os.environ.get("PAWN_SPARK_STUDIO_ENV", "/etc/default/spark-studio"),
            spark_studio_python=os.environ.get(
                "PAWN_SPARK_STUDIO_PYTHON",
                "/opt/imagination-studio/runtime/venv/bin/python",
            ),
            spark_remote_tmp=os.environ.get("PAWN_SPARK_REMOTE_TMP", "/tmp/infinite-pawn-work"),
            comfy_url=os.environ.get("PAWN_COMFY_URL", "http://localhost:8188").rstrip("/"),
            spark_mode_url=os.environ.get("PAWN_SPARK_MODE_URL", "").rstrip("/"),
            spark_auto_switch=_env_bool("PAWN_SPARK_AUTO_SWITCH", False),
            spark_llm_mode=os.environ.get("PAWN_SPARK_LLM_MODE", "qwen4_fp8"),
            spark_video_mode=os.environ.get("PAWN_SPARK_VIDEO_MODE", "studio"),
            video_width=max(256, width),
            video_height=max(256, height),
            video_frames=frames,
            video_steps=max(1, _env_int("PAWN_VIDEO_STEPS", 8)),
            host=os.environ.get("PAWN_HOST", "0.0.0.0"),
            port=_env_int("PAWN_PORT", 8095),
            enable_iptv=_env_bool("PAWN_ENABLE_IPTV", False),
            enable_vod=_env_bool("PAWN_ENABLE_VOD", False),
            enable_submissions=_env_bool("PAWN_ENABLE_SUBMISSIONS", False),
            enable_legacy_api=_env_bool("PAWN_ENABLE_LEGACY_API", False),
            coolify_ssh=os.environ.get("PAWN_COOLIFY_SSH", "").strip(),
            coolify_app_uuid=os.environ.get("PAWN_COOLIFY_APP_UUID", "").strip(),
            coolify_auto_sync=_env_bool("PAWN_COOLIFY_AUTO_SYNC", False),
            active_episodes=_env_int("PAWN_ACTIVE_EPISODES", 0),
        )


def load_show_bible(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid show bible YAML: {path}")
    return data
