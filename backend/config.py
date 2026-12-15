"""Application configuration.

All settings are read from environment variables. A `.env` file in the
repository root (or in `backend/`) is loaded automatically, so local
configuration can live there. See `.env.example` for every option.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
ROOT_DIR = BACKEND_DIR.parent

# Load the root .env first, then backend/.env (which can override it).
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env", override=True)


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


def _resolve(path: str) -> Path:
    """Relative paths are resolved against the backend directory."""
    p = Path(path)
    return p if p.is_absolute() else (BACKEND_DIR / p).resolve()


def _model_path(value: str) -> str:
    return str(_resolve(value)) if ("/" in value or "\\" in value) else value


@dataclass
class Settings:
    # Model
    # A bare name such as "yolov8n.pt" is downloaded into the current folder;
    # a path such as "weights/yolov8n.pt" is resolved against backend/.
    model_path: str = field(default_factory=lambda: _model_path(os.getenv("MODEL_PATH", "weights/yolov8n.pt")))
    device: str = field(default_factory=lambda: os.getenv("DEVICE", "auto"))  # auto | cpu | cuda | mps
    conf_threshold: float = field(default_factory=lambda: float(os.getenv("CONF_THRESHOLD", "0.35")))
    iou_threshold: float = field(default_factory=lambda: float(os.getenv("IOU_THRESHOLD", "0.45")))
    inference_size: int = field(default_factory=lambda: int(os.getenv("INFERENCE_SIZE", "640")))

    # Preprocessing
    max_image_side: int = field(default_factory=lambda: int(os.getenv("MAX_IMAGE_SIDE", "1280")))
    enhance_contrast: bool = field(default_factory=lambda: _get_bool("ENHANCE_CONTRAST", False))

    # API
    max_upload_mb: float = field(default_factory=lambda: float(os.getenv("MAX_UPLOAD_MB", "10")))
    cors_origins: list[str] = field(
        default_factory=lambda: _get_list("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    )

    # Storage and logs
    db_path: Path = field(default_factory=lambda: _resolve(os.getenv("DB_PATH", "data/detecto.db")))
    log_dir: Path = field(default_factory=lambda: _resolve(os.getenv("LOG_DIR", "logs")))

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


def get_settings() -> Settings:
    return Settings()
