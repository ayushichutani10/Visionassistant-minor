from ..schemas import ServiceResult
from ._placeholder import unavailable_result
from .preprocessing import PreprocessedImage


def analyze(image: PreprocessedImage, query: str | None = None) -> ServiceResult:
    """Read expiry dates using the original-resolution image when recognition is available."""
    return unavailable_result("expiry", image, query, "Expiry date recognition is not available yet.")
