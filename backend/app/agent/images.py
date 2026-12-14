"""Single-turn session inputs. Prepare off the event loop at trusted ingress."""

from hashlib import sha256

from ..services.preprocessing import PreprocessedImage
from .image_context import TrustedImageContext


class SessionImage(TrustedImageContext):
    def __init__(self, prepared: PreprocessedImage):
        super().__init__(prepared)
        # Bind retries to actual oriented pixels, without keeping a second full buffer.
        digest = sha256(prepared.quality.model_dump_json().encode())
        for image in (prepared.original, prepared.resized):
            digest.update(str(image.size).encode())
            for y in range(0, image.height, 64):
                with image.crop((0, y, image.width, min(image.height, y + 64))) as strip:
                    digest.update(strip.tobytes())
            if prepared.original is prepared.resized:
                break
        self.digest = digest.digest()
