from dataclasses import dataclass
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


def preprocess_image(file: BinaryIO, settings: PreprocessingSettings) -> PreprocessedImage:
    """Prepare a validated upload and retain the full-resolution, oriented RGB image."""
    file.seek(0)
    try:
        with Image.open(file) as image:
            ImageOps.exif_transpose(image, in_place=True)
            original = image.convert("RGB")
    except (OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageValidationError(422, "Image content is invalid or corrupted") from exc
    finally:
        file.seek(0)

    resized = original
    if original.width > settings.max_width or original.height > settings.max_height:
        resized = original.copy()
        resized.thumbnail((settings.max_width, settings.max_height), Image.Resampling.LANCZOS)

    return PreprocessedImage(original, resized, assess_quality(original, settings))
