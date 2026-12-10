from math import isfinite
from dataclasses import replace
from threading import Lock
from time import perf_counter

from PIL import Image

from ..config import OCRSettings, load_ocr_settings
from ..language import LANGUAGE_CODES, Language
from ..schemas import BoundingBox, ImageDimensions, OCRResult, ServiceResult, ServiceWarning, TextRegion
from .preprocessing import PreprocessedImage

EMPTY_RESPONSE = "No readable text was detected. Try moving closer or improving the lighting."
UNCERTAIN_RESPONSE = "Some text may be missing or inaccurate."
UNCERTAINTY_THRESHOLD = 0.75
_reader_lock = Lock()
_reader = None
_reader_settings = None


class MissingOCRWeights(FileNotFoundError):
    pass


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


def recognize_text(image: PreprocessedImage, *, languages: tuple[Language, ...] | None = None) -> OCRResult:
    """Recognize ordered text regions on a validated, preprocessed image."""
    global _reader, _reader_settings
    with _reader_lock:
        settings = load_ocr_settings()
        if languages is not None:
            settings = replace(settings, languages=languages)
        if _reader is None or settings != _reader_settings:
            _reader = _load_reader(settings)
            _reader_settings = settings
        lines = _read_lines(_reader, image.resized)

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
