from dataclasses import dataclass
import math
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import PreprocessingSettings
from ..schemas import ImageQuality, QualityWarning
from .image_validation import ImageValidationError


@dataclass(frozen=True)
class PreprocessedImage:
    original: Image.Image
    resized: Image.Image
    quality: ImageQuality


def _fit_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """Match Pillow's Image.thumbnail aspect-ratio bounds without copying the full image."""
    aspect = width / height
    if max_width / max_height >= aspect:
        target_w = max(
            min(math.floor(max_height * aspect), math.ceil(max_height * aspect),
                key=lambda n: abs(aspect - n / max_height)),
            1,
        )
        return target_w, max_height
    target_h = max(
        min(math.floor(max_width / aspect), math.ceil(max_width / aspect),
            key=lambda n: 0 if n == 0 else abs(aspect - max_width / n)),
        1,
    )
    return max_width, target_h


def assess_quality(image: Image.Image, settings: PreprocessingSettings) -> ImageQuality:
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    _, standard_deviation = cv2.meanStdDev(laplacian)
    variance = float(standard_deviation[0, 0]) ** 2
    brightness = cv2.mean(gray)[0]

    warnings = []
    if variance < settings.blur_threshold:
        warnings.append(QualityWarning(
            code="blurry", message="The image is blurry. Please hold your camera steady."
        ))
    if brightness < settings.dark_threshold:
        warnings.append(QualityWarning(
            code="too_dark", message="The image is too dark. Please move towards better lighting."
        ))
    elif brightness > settings.bright_threshold:
        warnings.append(QualityWarning(
            code="too_bright", message="The image is too bright. Please move away from direct light."
        ))
    return ImageQuality(laplacian_variance=variance, mean_brightness=brightness, warnings=warnings)


def _orient_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and return a standalone RGB Image without extra copies when already RGB."""
    ImageOps.exif_transpose(image, in_place=True)
    if image.mode == "RGB" and getattr(image, "fp", None) is None:
        return image
    rgb = image.convert("RGB")
    image.close()
    return rgb


def preprocess_image(
    file: BinaryIO,
    settings: PreprocessingSettings,
    *,
    decoded: Image.Image | None = None,
) -> PreprocessedImage:
    """Prepare a validated upload and retain the full-resolution, oriented RGB image.

    When `decoded` is provided by `validate_and_load_image`, ownership of `decoded`
    transfers to this function and avoids re-decoding the upload stream.
    """
    if decoded is not None:
        try:
            original = _orient_rgb(decoded)
        except (OSError, SyntaxError, ValueError, EOFError) as exc:
            decoded.close()
            raise ImageValidationError(422, "Image content is invalid or corrupted") from exc
        except BaseException:
            decoded.close()
            raise
    else:
        file.seek(0)
        try:
            with Image.open(file) as opened:
                opened.load()
                if getattr(opened, "fp", None) is file:
                    opened.fp = None
                ImageOps.exif_transpose(opened, in_place=True)
                original = opened.convert("RGB")
        except (OSError, SyntaxError, ValueError, EOFError) as exc:
            raise ImageValidationError(422, "Image content is invalid or corrupted") from exc
        finally:
            file.seek(0)

    resized = original
    if original.width > settings.max_width or original.height > settings.max_height:
        resized = original.resize(
            _fit_size(original.width, original.height, settings.max_width, settings.max_height),
            Image.Resampling.LANCZOS,
            reducing_gap=2.0,
        )

    return PreprocessedImage(original, resized, assess_quality(original, settings))
