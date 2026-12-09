from time import perf_counter

from ..schemas import ServiceName, ServiceResult, ServiceWarning
from .preprocessing import PreprocessedImage


def unavailable_result(
    service_name: ServiceName,
    image: PreprocessedImage,
    query: str | None,
    spoken_response: str,
) -> ServiceResult:
    started = perf_counter()
    if not isinstance(image, PreprocessedImage) or (query is not None and not isinstance(query, str)):
        return ServiceResult(
            service_name=service_name,
            status="error",
            warnings=[ServiceWarning(
                code="invalid_input", message="Expected a preprocessed image and optional text query."
            )],
            spoken_response="Please provide an image and, if needed, a text question.",
            processing_time_ms=(perf_counter() - started) * 1000,
        )
    return ServiceResult(
        service_name=service_name,
        status="not_implemented",
        warnings=list(image.quality.warnings),
        spoken_response=spoken_response,
        processing_time_ms=(perf_counter() - started) * 1000,
    )
