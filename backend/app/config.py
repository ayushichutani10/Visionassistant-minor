from dataclasses import dataclass
from math import isfinite
from os import getenv

from dotenv import load_dotenv

DEFAULT_CORS_ORIGINS = ",".join(
    f"http://{host}:{port}"
    for host in ("localhost", "127.0.0.1")
    for port in (3000, 5173, 5500)
)


@dataclass(frozen=True)
class PreprocessingSettings:
    max_width: int
    max_height: int
    blur_threshold: float
    dark_threshold: float
    bright_threshold: float

    def __post_init__(self):
        if min(self.max_width, self.max_height) <= 0:
            raise ValueError("Preprocessing dimensions must be positive")
        if not isfinite(self.blur_threshold) or self.blur_threshold < 0:
            raise ValueError("Blur threshold must be finite and nonnegative")
        if not 0 <= self.dark_threshold < self.bright_threshold <= 255:
            raise ValueError("Brightness thresholds must be ordered and within 0–255")


@dataclass(frozen=True)
class Settings:
    cors_origins: tuple[str, ...]
    log_level: str
    max_upload_bytes: int
    preprocessing: PreprocessingSettings


def load_settings() -> Settings:
    load_dotenv()
    origins = getenv("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    max_upload_bytes = int(getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    if max_upload_bytes <= 0:
        raise ValueError("MAX_UPLOAD_BYTES must be positive")
    return Settings(
        cors_origins=tuple(filter(None, map(str.strip, origins.split(",")))),
        log_level=getenv("LOG_LEVEL", "INFO").strip().upper(),
        max_upload_bytes=max_upload_bytes,
        preprocessing=PreprocessingSettings(
            max_width=int(getenv("PREPROCESS_MAX_WIDTH", "2048")),
            max_height=int(getenv("PREPROCESS_MAX_HEIGHT", "2048")),
            blur_threshold=float(getenv("IMAGE_BLUR_THRESHOLD", "100")),
            dark_threshold=float(getenv("IMAGE_DARK_THRESHOLD", "45")),
            bright_threshold=float(getenv("IMAGE_BRIGHT_THRESHOLD", "215")),
        ),
    )
