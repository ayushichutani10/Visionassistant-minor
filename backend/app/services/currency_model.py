"""Shared MobileNetV3 currency input and local checkpoint inference."""

import logging
from collections.abc import Mapping
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import BinaryIO, NamedTuple

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)
CLASSES = ("10", "20", "50", "100", "200", "500", "2000", "background")
CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}
SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
PADDING = tuple(round(mean * 255) for mean in MEAN)
INPUT_POLICY = "EXIF transpose, RGB, aspect-fit and centered ImageNet-mean padding"
ARCHITECTURE = "torchvision.mobilenet_v3_small"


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


def load_model(path: Path, device: str):
    if not path.is_file():
        raise ModelUnavailable(f"Currency checkpoint does not exist: {path}")
    try:
        import torch
        from torch import nn
        from torchvision.models import mobilenet_v3_small

        payload = torch.load(path, weights_only=True, map_location="cpu")
        if not isinstance(payload, Mapping) or (
            payload.get("architecture") != ARCHITECTURE
            or payload.get("class_to_index") != CLASS_TO_INDEX
            or payload.get("input_size") != [SIZE, SIZE]
            or payload.get("normalization") != {"mean": list(MEAN), "std": list(STD)}
            or payload.get("input_policy") != INPUT_POLICY
        ):
            raise ValueError("Currency checkpoint metadata does not match this classifier")
        model = mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
        model.load_state_dict(payload["model"], strict=True)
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
        self._lock = Lock()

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
                if logits.shape != (1, len(CLASSES)) or not torch.isfinite(logits).all().item():
                    raise ValueError("Currency classifier returned invalid logits")
                scores, indices = logits.softmax(dim=1).topk(2, dim=1)
                first, second = scores[0].tolist()
                label = CLASSES[indices[0, 0].item()]
            return Prediction(label, first, second, (perf_counter() - started) * 1000)
