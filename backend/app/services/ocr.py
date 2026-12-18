import logging
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from PIL import Image

from ..config import OCRSettings, load_ocr_settings
from ..language import LANGUAGE_CODES, Language
from ..schemas import BoundingBox, ImageDimensions, OCRResult, ServiceResult, ServiceWarning, TextRegion
from .preprocessing import PreprocessedImage

logger = logging.getLogger(__name__)
EMPTY_RESPONSE = "No readable text was detected. Try moving closer or improving the lighting."
UNCERTAIN_RESPONSE = "Some text may be missing or inaccurate."
UNCERTAINTY_THRESHOLD = 0.75
MAX_CACHED_READERS = 4
MAX_LIVE_READERS = 6

CacheKey = tuple[Path, tuple[Language, ...]]


@dataclass
class _ReaderEntry:
    reader: Any
    infer_lock: Lock = field(default_factory=Lock)
    in_use: int = 0
    retired: bool = False
    ended: bool = False


_cache_lock = Lock()
_readers: OrderedDict[CacheKey, _ReaderEntry] = OrderedDict()
_retired: list[_ReaderEntry] = []
_live_readers = 0
_has_loaded_readers = False
_ocr_warmed = False


class MissingOCRWeights(FileNotFoundError):
    pass


class OCRReaderCapacityError(RuntimeError):
    """Raised when total live native OCR readers (cached + retired-in-use) hit MAX_LIVE_READERS."""


def _load_reader(settings: OCRSettings):
    languages = [LANGUAGE_CODES[language] for language in settings.languages]
    for language in languages:
        model = settings.model_dir / f"{language}.traineddata"
        if not model.is_file():
            raise MissingOCRWeights(f"Expected a local OCR model at {model}")

    from tesserocr import OEM, PSM, PyTessBaseAPI

    return PyTessBaseAPI(
        path=str(settings.model_dir), lang="+".join(languages), oem=OEM.LSTM_ONLY, psm=PSM.AUTO
    )


def _read_lines(reader, image: Image.Image):
    from tesserocr import RIL

    try:
        reader.SetImage(image)
        reader.Recognize()
        iterator = reader.GetIterator()
        lines = []
        # Tesseract's layout iterator retains reading order across blocks and columns.
        while iterator:
            if not iterator.Empty(RIL.TEXTLINE):
                lines.append((
                    iterator.GetUTF8Text(RIL.TEXTLINE),
                    iterator.Confidence(RIL.TEXTLINE) / 100,
                    iterator.BoundingBox(RIL.TEXTLINE),
                ))
            if not iterator.Next(RIL.TEXTLINE):
                break
        return lines
    finally:
        reader.Clear()


def _cache_key(settings: OCRSettings) -> CacheKey:
    return (settings.model_dir.expanduser().resolve(), tuple(settings.languages))


def _safe_end(entry: _ReaderEntry) -> None:
    end = getattr(entry.reader, "End", None)
    if callable(end):
        try:
            end()
        except Exception as exc:
            logger.warning("OCR reader cleanup failed (%s)", type(exc).__name__)


def _finish_ending(entries: list[_ReaderEntry]) -> None:
    """Invoke End() outside _cache_lock and release live-reader capacity only after End() completes."""
    global _live_readers
    for entry in entries:
        try:
            _safe_end(entry)
        finally:
            with _cache_lock:
                _live_readers -= 1


def _retire_entry_locked(entry: _ReaderEntry, to_end: list[_ReaderEntry]) -> None:
    entry.retired = True
    if entry.in_use == 0 and not entry.ended:
        entry.ended = True
        to_end.append(entry)
    elif entry.in_use > 0 and entry not in _retired:
        _retired.append(entry)


def _pop_idle_for_capacity_locked() -> _ReaderEntry:
    global _has_loaded_readers
    idle_key = next((key for key, item in _readers.items() if item.in_use == 0), None)
    if idle_key is None:
        raise OCRReaderCapacityError("OCR native reader capacity reached")
    victim = _readers.pop(idle_key)
    victim.retired = True
    victim.ended = True
    _has_loaded_readers = bool(_readers)
    return victim


def _evict_if_needed_locked(to_end: list[_ReaderEntry]) -> None:
    global _has_loaded_readers
    while len(_readers) > MAX_CACHED_READERS:
        victim_key = next(
            (key for key, item in _readers.items() if item.in_use == 0),
            next(iter(_readers)),
        )
        victim = _readers.pop(victim_key)
        _retire_entry_locked(victim, to_end)
    _has_loaded_readers = bool(_readers)


def _acquire_entry(settings: OCRSettings) -> tuple[_ReaderEntry, list[_ReaderEntry]]:
    global _has_loaded_readers, _live_readers
    key = _cache_key(settings)
    while True:
        victim = None
        to_end: list[_ReaderEntry] = []
        with _cache_lock:
            entry = _readers.get(key)
            if entry is not None:
                _readers.move_to_end(key)
                entry.in_use += 1
                return entry, []
            if _live_readers >= MAX_LIVE_READERS:
                victim = _pop_idle_for_capacity_locked()
            else:
                reader = _load_reader(settings)
                _live_readers += 1
                entry = _ReaderEntry(reader=reader, in_use=1)
                _readers[key] = entry
                _evict_if_needed_locked(to_end)
                return entry, to_end
        # End the evicted idle reader before decrementing _live_readers and retrying.
        _finish_ending([victim])


def _release_entry(entry: _ReaderEntry) -> None:
    should_end = False
    with _cache_lock:
        entry.in_use -= 1
        if entry.retired and entry.in_use == 0 and not entry.ended:
            entry.ended = True
            if entry in _retired:
                _retired.remove(entry)
            should_end = True
    if should_end:
        _finish_ending([entry])


def is_loaded() -> bool:
    """Passive, lock-free snapshot indicating whether any OCR reader is cached."""
    return _has_loaded_readers


def is_warmed() -> bool:
    """Passive, lock-free snapshot indicating whether OCR startup warm-up succeeded."""
    return _has_loaded_readers and _ocr_warmed


def cached_profiles() -> tuple[tuple[Language, ...], ...]:
    with _cache_lock:
        return tuple(languages for _, languages in _readers)


def live_reader_count() -> int:
    """Total live native OCR readers (cached, retired-in-use, and currently closing)."""
    with _cache_lock:
        return _live_readers


def retired_reader_count() -> int:
    """Retired OCR readers still awaiting active inference lease release."""
    with _cache_lock:
        return len(_retired)


def warmup() -> bool:
    """Initialize the default configured OCR profile into the bounded cache."""
    global _has_loaded_readers, _ocr_warmed, _live_readers
    try:
        settings = load_ocr_settings()
        key = _cache_key(settings)
        while True:
            victim = None
            to_end: list[_ReaderEntry] = []
            with _cache_lock:
                existing = _readers.get(key)
                if existing is not None:
                    _readers.move_to_end(key)
                    _has_loaded_readers = True
                    _ocr_warmed = True
                    return True
                if _live_readers >= MAX_LIVE_READERS:
                    victim = _pop_idle_for_capacity_locked()
                else:
                    reader = _load_reader(settings)
                    _live_readers += 1
                    _readers[key] = _ReaderEntry(reader=reader)
                    _evict_if_needed_locked(to_end)
                    _ocr_warmed = True
                    break
            _finish_ending([victim])
        _finish_ending(to_end)
        return True
    except Exception as exc:
        with _cache_lock:
            _ocr_warmed = False
        logger.warning("OCR warm-up failed (%s)", type(exc).__name__)
        return False


def close_readers() -> None:
    """Idempotently retire all cached readers; active inferences end on lease release."""
    global _has_loaded_readers, _ocr_warmed
    to_end: list[_ReaderEntry] = []
    with _cache_lock:
        while _readers:
            _, entry = _readers.popitem(last=False)
            _retire_entry_locked(entry, to_end)
        _has_loaded_readers = False
        _ocr_warmed = False
    _finish_ending(to_end)


def recognize_text(image: PreprocessedImage, *, languages: tuple[Language, ...] | None = None) -> OCRResult:
    """Recognize ordered text regions on a validated, preprocessed image."""
    settings = load_ocr_settings()
    if languages is not None:
        settings = replace(settings, languages=languages)
    entry, evicted = _acquire_entry(settings)
    try:
        _finish_ending(evicted)
        with entry.infer_lock:
            lines = _read_lines(entry.reader, image.resized)
    finally:
        _release_entry(entry)

    width, height = image.original.size
    scale_x = width / image.resized.width
    scale_y = height / image.resized.height
    regions = []
    for text, confidence, coordinates in lines:
        text = (text or "").strip()
        if not text or not isfinite(confidence) or not settings.confidence <= confidence <= 1:
            continue
        if coordinates is None:
            continue
        left, top, right, bottom = coordinates
        box = BoundingBox(
            x_min=max(0.0, left * scale_x),
            y_min=max(0.0, top * scale_y),
            x_max=min(width, right * scale_x),
            y_max=min(height, bottom * scale_y),
        )
        if box.x_min < box.x_max and box.y_min < box.y_max:
            regions.append(TextRegion(text=text, confidence=confidence, bounding_box=box))

    return OCRResult(
        text="\n".join(region.text for region in regions),
        regions=regions,
        image_size=ImageDimensions(width=width, height=height),
        languages=settings.languages,
    )


def analyze(
    image: PreprocessedImage, query: str | None = None, *, languages: tuple[Language, ...] | None = None
) -> ServiceResult:
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return ServiceResult(
            service_name="ocr",
            status="error",
            warnings=[ServiceWarning(
                code="invalid_input", message="Expected a preprocessed image and optional text query."
            )],
            spoken_response="Please provide an image and, if needed, a text question.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )

    result = recognize_text(image, languages=languages) if languages else recognize_text(image)
    warnings = list(image.quality.warnings)
    confidence = None
    spoken_response = EMPTY_RESPONSE
    if result.regions:
        scores = [region.confidence for region in result.regions]
        confidence = sum(scores) / len(scores)
        spoken_response = result.text
        if min(scores) < UNCERTAINTY_THRESHOLD:
            warnings.append(ServiceWarning(code="low_text_confidence", message=UNCERTAIN_RESPONSE))
            spoken_response = f"{UNCERTAIN_RESPONSE}\n{spoken_response}"
        if image.quality.warnings:
            guidance = " ".join(warning.message for warning in image.quality.warnings)
            spoken_response = f"{spoken_response}\n{guidance}"

    return ServiceResult(
        service_name="ocr",
        status="ok",
        result=result.model_dump(mode="json"),
        confidence=confidence,
        warnings=warnings,
        spoken_response=spoken_response,
        processing_time_ms=(perf_counter() - started) * 1000,
    )
