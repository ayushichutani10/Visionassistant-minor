from ..schemas import ServiceResult
from ._placeholder import unavailable_result
from .preprocessing import PreprocessedImage


def analyze(image: PreprocessedImage, query: str | None = None) -> ServiceResult:
    """Recognize currency with access to both image resolutions."""
    return unavailable_result("currency", image, query, "Currency recognition is not available yet.")
