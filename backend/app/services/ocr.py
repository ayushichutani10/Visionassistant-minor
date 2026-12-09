from ..schemas import ServiceResult
from ._placeholder import unavailable_result
from .preprocessing import PreprocessedImage


def analyze(image: PreprocessedImage, query: str | None = None) -> ServiceResult:
    """Read text using the original-resolution image when recognition is available."""
    return unavailable_result("ocr", image, query, "Text recognition is not available yet.")
