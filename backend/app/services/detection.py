import logging
from collections import Counter
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

from PIL import Image

from ..config import load_detection_settings
from ..schemas import BoundingBox, DetectedObject, DetectionResult, ImageDimensions, ServiceResult, ServiceWarning
from .preprocessing import PreprocessedImage

logger = logging.getLogger(__name__)
_model_lock = Lock()
_model = None
_model_warmed = False
WARMUP_IMAGE_SIZE = (640, 640)

_POSITION_PHRASES = {"left": "on your left", "center": "in the center", "right": "on your right"}
_COUNT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_PLURALS = {
    "person": "people", "sheep": "sheep", "mouse": "mice", "knife": "knives",
    "skis": "pairs of skis", "scissors": "pairs of scissors",
}


def _load_model(path: Path):
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise FileNotFoundError(f"Expected a local YOLO .pt checkpoint at {path}")

    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


def _prediction_device(device: str) -> str:
    if device == "mps":
        from torch.backends import mps

        if not mps.is_available():
            logger.warning("YOLO MPS is unavailable. Using CPU.")
            return "cpu"
    return device


def _horizontal_position(center: float, width: int) -> Literal["left", "center", "right"]:
    if center < width / 3:
        return "left"
    if center >= 2 * width / 3:
        return "right"
    return "center"


def _describe(objects: list[DetectedObject]) -> str:
    if not objects:
        return "No recognizable objects were detected."

    groups = Counter((obj.label, obj.position) for obj in objects)
    sentences = []
    for (label, position), count in groups.most_common(4):
        where = _POSITION_PHRASES[position]
        if count == 1:
            if label in {"skis", "scissors"}:
                name = f"a pair of {label}"
            else:
                article = "an" if label[0] in "aeiou" else "a"
                name = f"{article} {label}"
            sentences.append(f"There is {name} {where}.")
        else:
            number = _COUNT_WORDS[count] if count < len(_COUNT_WORDS) else str(count)
            suffix = "es" if label.endswith(("s", "ch", "sh", "x", "z")) else "s"
            plural = _PLURALS.get(label, label + suffix)
            sentences.append(f"{number.capitalize()} {plural} are visible {where}.")
    if len(groups) > len(sentences):
        sentences.append("Other objects are also visible.")
    return " ".join(sentences)


def is_loaded() -> bool:
    return _model is not None


def is_warmed() -> bool:
    return _model is not None and _model_warmed


def warmup() -> bool:
    """Load local YOLO weights and run one synthetic RGB inference under the model lock."""
    global _model, _model_warmed
    with _model_lock:
        if _model is not None and _model_warmed:
            return True
        if _model is None:
            _model_warmed = False
        try:
            settings = load_detection_settings()
            if _model is None:
                _model = _load_model(settings.model_path)
            with Image.new("RGB", WARMUP_IMAGE_SIZE, (128, 128, 128)) as synthetic:
                _model.predict(
                    source=synthetic,
                    device=_prediction_device(settings.device),
                    conf=settings.confidence,
                    max_det=settings.max_detections,
                    save=False,
                    verbose=False,
                )
            _model_warmed = True
            return True
        except Exception as exc:
            _model_warmed = False
            logger.warning("YOLO warm-up failed (%s)", type(exc).__name__)
            return False


def analyze(image: PreprocessedImage, query: str | None = None) -> ServiceResult:
    global _model, _model_warmed
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return ServiceResult(
            service_name="detection",
            status="error",
            warnings=[ServiceWarning(
                code="invalid_input", message="Expected a preprocessed image and optional text query."
            )],
            spoken_response="Please provide an image and, if needed, a text question.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )

    # Ultralytics reuses mutable predictor state. Serialize initialization and use.
    with _model_lock:
        settings = load_detection_settings()
        if _model is None:
            _model_warmed = False
            _model = _load_model(settings.model_path)
        prediction = _model.predict(
            source=image.resized,
            device=_prediction_device(settings.device),
            conf=settings.confidence,
            max_det=settings.max_detections,
            save=False,
            verbose=False,
        )[0]
        _model_warmed = True
        boxes = prediction.boxes
        rows = list(zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True))
        names = prediction.names

    width, height = image.original.size
    # Results.xyxy already accounts for YOLO letterboxing, in source (resized) pixels.
    scale_x = width / image.resized.width
    scale_y = height / image.resized.height
    objects = []
    for coordinates, confidence, class_id in rows:
        if not isfinite(confidence) or confidence < settings.confidence:
            continue
        if not all(map(isfinite, coordinates)):
            continue
        x_min, y_min, x_max, y_max = coordinates
        box = BoundingBox(
            x_min=max(0.0, x_min * scale_x),
            y_min=max(0.0, y_min * scale_y),
            x_max=min(width, x_max * scale_x),
            y_max=min(height, y_max * scale_y),
        )
        if box.x_min >= box.x_max or box.y_min >= box.y_max:
            continue
        objects.append(DetectedObject(
            label=names[int(class_id)],
            confidence=confidence,
            bounding_box=box,
            position=_horizontal_position((box.x_min + box.x_max) / 2, width),
        ))
    objects.sort(key=lambda obj: obj.confidence, reverse=True)
    objects = objects[:settings.max_detections]
    result = DetectionResult(
        image_size=ImageDimensions(width=width, height=height), count=len(objects), objects=objects
    )
    return ServiceResult(
        service_name="detection",
        status="ok",
        result=result.model_dump(mode="json"),
        confidence=objects[0].confidence if objects else None,
        warnings=list(image.quality.warnings),
        spoken_response=_describe(objects),
        processing_time_ms=(perf_counter() - started) * 1000,
    )
