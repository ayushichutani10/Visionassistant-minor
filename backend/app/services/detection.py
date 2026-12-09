from ..schemas import ServiceResult
from ._placeholder import unavailable_result
from .preprocessing import PreprocessedImage


def analyze(image: PreprocessedImage, query: str | None = None) -> ServiceResult:
    """Detect objects using the processed image when recognition is available."""
    return unavailable_result("detection", image, query, "Object detection is not available yet.")
