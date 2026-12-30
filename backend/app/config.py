from dataclasses import dataclass
from functools import cache
from math import isfinite
from os import getenv
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from .language import LANGUAGE_CODES, normalize_ocr_languages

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
    model_warmup: bool = False


@dataclass(frozen=True)
class DetectionSettings:
    model_path: Path
    confidence: float
    max_detections: int
    device: str

    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("YOLO_CONFIDENCE must be between 0 and 1")
        if self.max_detections < 1:
            raise ValueError("YOLO_MAX_DETECTIONS must be positive")
        if self.device not in {"cpu", "mps"}:
            raise ValueError("YOLO_DEVICE must be cpu or mps")


@cache
def load_detection_settings() -> DetectionSettings:
    load_dotenv()
    default_path = Path(__file__).resolve().parents[2] / "ml/models/yolo11n.pt"
    return DetectionSettings(
        model_path=Path(getenv("YOLO_MODEL_PATH", str(default_path))).expanduser().resolve(),
        confidence=float(getenv("YOLO_CONFIDENCE", "0.35")),
        max_detections=int(getenv("YOLO_MAX_DETECTIONS", "20")),
        device=getenv("YOLO_DEVICE", "cpu").strip().lower(),
    )


@dataclass(frozen=True)
class OCRSettings:
    model_dir: Path
    languages: tuple[str, ...]
    confidence: float

    def __post_init__(self):
        if not self.languages or any(lang not in LANGUAGE_CODES for lang in self.languages):
            raise ValueError("OCR_LANGUAGES must contain one or more of en, hi, and ta")
        if not 0 <= self.confidence <= 1:
            raise ValueError("OCR_CONFIDENCE must be between 0 and 1")


@cache
def load_ocr_settings() -> OCRSettings:
    load_dotenv()
    default_dir = Path(__file__).resolve().parents[2] / "ml/models/ocr"
    languages = normalize_ocr_languages(getenv("OCR_LANGUAGES", "en,hi"))
    return OCRSettings(
        model_dir=Path(getenv("OCR_MODEL_DIR", str(default_dir))).expanduser().resolve(),
        languages=languages,
        confidence=float(getenv("OCR_CONFIDENCE", "0.50")),
    )


@dataclass(frozen=True)
class CurrencySettings:
    enabled: bool = False
    model_path: Path = Path(__file__).resolve().parents[2] / "ml/models/currency_selected_v3_calibrated.pth"
    device: str = "cpu"
    confidence_threshold: float = 0.90

    def __post_init__(self):
        if self.device not in {"cpu", "mps"}:
            raise ValueError("CURRENCY_DEVICE must be cpu or mps")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("CURRENCY_CONFIDENCE_THRESHOLD must be between 0 and 1")


@cache
def load_currency_settings() -> CurrencySettings:
    load_dotenv()
    enabled = getenv("CURRENCY_ENABLED", "false").strip().lower()
    if enabled in {"false", "0", "no", "off"}:
        return CurrencySettings()
    if enabled not in {"true", "1", "yes", "on"}:
        raise ValueError("CURRENCY_ENABLED must be a boolean")
    return CurrencySettings(
        enabled=True,
        model_path=Path(getenv("CURRENCY_MODEL_PATH", str(CurrencySettings.model_path))).expanduser().resolve(),
        device=getenv("CURRENCY_DEVICE", "cpu").strip().lower(),
        confidence_threshold=float(getenv("CURRENCY_CONFIDENCE_THRESHOLD", "0.90")),
    )


@dataclass(frozen=True)
class ExpirySettings:
    timezone: ZoneInfo = ZoneInfo("Asia/Kolkata")
    soon_days: int = 30
    minimum_ocr_confidence: float = 0.75

    def __post_init__(self):
        if self.soon_days < 0:
            raise ValueError("EXPIRY_SOON_DAYS must be nonnegative")
        if not 0 <= self.minimum_ocr_confidence <= 1:
            raise ValueError("EXPIRY_MIN_OCR_CONFIDENCE must be between 0 and 1")


@cache
def load_expiry_settings() -> ExpirySettings:
    load_dotenv()
    return ExpirySettings(
        timezone=ZoneInfo(getenv("EXPIRY_TIMEZONE", "Asia/Kolkata")),
        soon_days=int(getenv("EXPIRY_SOON_DAYS", "30")),
        minimum_ocr_confidence=float(getenv("EXPIRY_MIN_OCR_CONFIDENCE", "0.75")),
    )


def _parse_bool(name: str, default: str) -> bool:
    value = getenv(name, default).strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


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
        model_warmup=_parse_bool("MODEL_WARMUP", "false"),
    )
