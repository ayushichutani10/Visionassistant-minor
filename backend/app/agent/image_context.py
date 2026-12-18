"""Single-use ownership of a trusted, already validated/preprocessed image.

This is an internal capability, never deserialized from provider or HTTP fields.
Creation transfers image ownership. Callers must not mutate or reuse its buffers.
"""

from threading import Lock
from typing import BinaryIO

from ..config import Settings
from ..services.image_validation import MAX_IMAGE_DIMENSION, validate_and_load_image
from ..services.preprocessing import PreprocessedImage, preprocess_image


class TrustedImageContext:
    def __init__(self, prepared: PreprocessedImage):
        if not isinstance(prepared, PreprocessedImage):
            raise ValueError("Expected a trusted preprocessed image")
        for image in (prepared.original, prepared.resized):
            if image.mode != "RGB" or not all(0 < side <= MAX_IMAGE_DIMENSION for side in image.size):
                raise ValueError("Invalid prepared image")
        self._image = prepared
        self._lock = Lock()
        self._claimed = False
        self._closing = False
        self._leases = 0

    @classmethod
    def from_upload(cls, source: BinaryIO, settings: Settings) -> "TrustedImageContext":
        """Synchronous trusted ingress. Call off the event loop in a bounded worker.

        Validates and decodes the upload once per request (never once per tool).
        The caller still owns the upload stream.
        """
        _, decoded = validate_and_load_image(source, settings.max_upload_bytes)
        try:
            prepared = preprocess_image(source, settings.preprocessing, decoded=decoded)
        except BaseException:
            decoded.close()
            raise
        return cls(prepared)

    def claim(self) -> bool:
        with self._lock:
            if self._claimed or self._closing:
                return False
            self._claimed = True
            return True

    def acquire_image(self) -> PreprocessedImage:
        with self._lock:
            if not self._claimed or self._closing or self._image is None:
                raise ValueError("Image context is unavailable")
            self._leases += 1
            return self._image

    def release_image(self) -> None:
        with self._lock:
            self._leases -= 1
            self._dispose_if_ready()

    def close(self) -> None:
        with self._lock:
            self._closing = True
            self._dispose_if_ready()

    def _dispose_if_ready(self) -> None:
        if self._closing and self._leases == 0 and self._image is not None:
            image, self._image = self._image, None
            image.original.close()
            if image.resized is not image.original:
                image.resized.close()

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._image is None
