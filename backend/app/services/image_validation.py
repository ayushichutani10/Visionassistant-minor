from dataclasses import dataclass
from io import SEEK_END
from typing import BinaryIO, cast

from PIL import Image

from ..schemas import ImageFormat

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_DIMENSION = 4096


@dataclass(frozen=True)
class ImageInfo:
    format: ImageFormat
    width: int
    height: int


class ImageValidationError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


def validate_image(file: BinaryIO, max_upload_bytes: int) -> ImageInfo:
    size = file.seek(0, SEEK_END)
    file.seek(0)
    if size > max_upload_bytes:
        raise ImageValidationError(413, "Image exceeds the upload size limit")
    if size == 0:
        raise ImageValidationError(422, "Image is empty")

    try:
        with Image.open(file) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise ImageValidationError(415, "Supported image formats are JPEG, PNG, and WEBP")
            width, height = image.size
            if not (0 < width <= MAX_IMAGE_DIMENSION and 0 < height <= MAX_IMAGE_DIMENSION):
                raise ImageValidationError(
                    422, f"Image dimensions must be between 1 and {MAX_IMAGE_DIMENSION} pixels per side"
                )
            info = ImageInfo(cast(ImageFormat, image.format), width, height)
            image.verify()

        file.seek(0)
        with Image.open(file) as image:
            image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageValidationError(422, "Image dimensions exceed the allowed limit") from exc
    except (OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageValidationError(422, "Image content is invalid or corrupted") from exc
    finally:
        file.seek(0)

    return info
