"""Shared currency classifier input policy and local checkpoint inference."""

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import BinaryIO, NamedTuple

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)
ACTIVE_CLASSES = ("10", "20", "50", "100", "200", "500", "background")
ACTIVE_CLASS_TO_INDEX = {label: index for index, label in enumerate(ACTIVE_CLASSES)}
LEGACY_CLASSES = ("10", "20", "50", "100", "200", "500", "2000", "background")
LEGACY_CLASS_TO_INDEX = {label: index for index, label in enumerate(LEGACY_CLASSES)}
CLASSES = LEGACY_CLASSES
CLASS_TO_INDEX = LEGACY_CLASS_TO_INDEX
SUPPORTED_DENOMINATIONS = frozenset({"10", "20", "50", "100", "200", "500"})
_VALID_SCHEMAS = (
    (ACTIVE_CLASSES, ACTIVE_CLASS_TO_INDEX),
    (LEGACY_CLASSES, LEGACY_CLASS_TO_INDEX),
)
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PADDING = tuple(round(mean * 255) for mean in MEAN)
INPUT_POLICY = "EXIF transpose, RGB, aspect-fit and centered ImageNet-mean padding"
ARCHITECTURE = "torchvision.mobilenet_v3_small"
SUPPORTED_ARCHITECTURES = frozenset({
    "torchvision.mobilenet_v3_small",
    "torchvision.mobilenet_v3_large",
    "torchvision.efficientnet_b0",
})


def decode_fitted(source: BinaryIO | Path) -> Image.Image:
    """Decode encoded input using the same JPEG draft rule as training."""
    with Image.open(source) as image:
        scale = min(1, 512 / max(image.size))
        if image.format == "JPEG" and scale < 1:
            image.draft("RGB", tuple(max(1, round(edge * scale)) for edge in image.size))
        return fit_rgb(ImageOps.exif_transpose(image).convert("RGB"))


def fit_rgb(image: Image.Image) -> Image.Image:
    return ImageOps.contain(image, (SIZE, SIZE), Image.Resampling.LANCZOS)


def pad(fitted: Image.Image) -> Image.Image:
    canvas = Image.new("RGB", (SIZE, SIZE), PADDING)
    canvas.paste(fitted, ((SIZE - fitted.width) // 2, (SIZE - fitted.height) // 2))
    return canvas


class ModelUnavailable(RuntimeError):
    pass


class Prediction(NamedTuple):
    label: str
    confidence: float
    runner_up_confidence: float
    duration_ms: float
    normalized_entropy: float = 0.0


def _resolve_classes(mapping: object) -> tuple[str, ...]:
    for classes, expected in _VALID_SCHEMAS:
        if mapping == expected:
            return classes
    raise ValueError("Currency checkpoint class mapping does not match supported 7-class or legacy 8-class schema")


def load_model(path: Path, device: str):
    if not path.is_file():
        raise ModelUnavailable(f"Currency checkpoint does not exist: {path}")
    try:
        import torch
        from torch import nn
        from torchvision.models import efficientnet_b0, mobilenet_v3_large, mobilenet_v3_small

        arch_builders = {
            "torchvision.mobilenet_v3_small": mobilenet_v3_small,
            "torchvision.mobilenet_v3_large": mobilenet_v3_large,
            "torchvision.efficientnet_b0": efficientnet_b0,
        }
        payload = torch.load(path, weights_only=True, map_location="cpu")
        arch = payload.get("architecture") if isinstance(payload, Mapping) else None
        if not isinstance(payload, Mapping) or (
            arch not in SUPPORTED_ARCHITECTURES
            or payload.get("input_size") != [SIZE, SIZE]
            or payload.get("normalization") != {"mean": list(MEAN), "std": list(STD)}
            or payload.get("input_policy") != INPUT_POLICY
        ):
            raise ValueError("Currency checkpoint metadata does not match this classifier")
        classes = _resolve_classes(payload.get("class_to_index"))
        temperature = float(payload.get("temperature", 1.0))
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Currency checkpoint calibration temperature must be finite and positive")
        model = arch_builders[arch](weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
        model.load_state_dict(payload["model"], strict=True)
        model._currency_classes = classes
        model._currency_temperature = temperature
        model._currency_architecture = arch
        if device == "mps" and not torch.backends.mps.is_available():
            logger.warning("Currency MPS is unavailable. Using CPU.")
            device = "cpu"
        return model.eval().to(device), device
    except Exception as exc:
        raise ModelUnavailable("Currency checkpoint could not be loaded") from exc


class CurrencyClassifier:
    def __init__(self, path: Path, device: str):
        self.path = path
        self.device = device
        self._loaded = None
        self._warmed = False
        self._lock = Lock()

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    @property
    def is_warmed(self) -> bool:
        return self._warmed

    @property
    def architecture(self) -> str | None:
        if self._loaded is None:
            return None
        return getattr(self._loaded[0], "_currency_architecture", ARCHITECTURE)

    def warmup(self) -> bool:
        dummy = Image.new("RGB", (SIZE, SIZE), PADDING)
        self.predict(dummy)
        self._warmed = True
        return True

    def predict(self, original: Image.Image, *, source: BinaryIO | None = None) -> Prediction:
        import torch
        from torchvision.transforms import functional as TF

        with self._lock:
            if self._loaded is None:
                self._loaded = load_model(self.path, self.device)
            model, device = self._loaded
            started = perf_counter()
            if source is None:
                fitted = fit_rgb(original.convert("RGB"))
            else:
                source.seek(0)
                try:
                    fitted = decode_fitted(source)
                finally:
                    source.seek(0)
            tensor = TF.normalize(TF.to_tensor(pad(fitted)), MEAN, STD)
            with torch.inference_mode():
                logits = model(tensor.unsqueeze(0).to(device))
                classes = getattr(model, "_currency_classes", None)
                if classes is None:
                    if logits.ndim == 2 and logits.shape[1] == len(ACTIVE_CLASSES):
                        classes = ACTIVE_CLASSES
                    elif logits.ndim == 2 and logits.shape[1] == len(LEGACY_CLASSES):
                        classes = LEGACY_CLASSES
                    else:
                        raise ValueError("Currency classifier returned unexpected logit shape")
                if logits.shape != (1, len(classes)) or not torch.isfinite(logits).all().item():
                    raise ValueError("Currency classifier returned invalid logits")
                temperature = float(getattr(model, "_currency_temperature", 1.0))
                if not math.isfinite(temperature) or temperature <= 0:
                    raise ValueError("Currency classifier calibration temperature is invalid")
                probs = (logits / temperature).softmax(dim=1)
                scores, indices = probs.topk(2, dim=1)
                first, second = scores[0].tolist()
                label = classes[indices[0, 0].item()]
                p_clamped = probs[0].clamp(min=1e-12)
                norm_entropy = float(-(p_clamped * p_clamped.log()).sum().item() / math.log(len(classes)))
            self._warmed = True
            return Prediction(label, first, second, (perf_counter() - started) * 1000, norm_entropy)
