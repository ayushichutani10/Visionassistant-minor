"""Bound native work without releasing capacity on response timeout.

No waiting queue is exposed: acquire a slot before submitting. A timed-out or
cancelled await abandons its result, not its underlying synchronous operation.
"""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore, Event

from .execution_models import OCRObservation, ToolOutcome
from .image_context import TrustedImageContext
from .tools.vision import check_expiry, invoke


@dataclass(repr=False)
class WorkHandle:
    future: Future
    abandoned: Event

    async def wait(self, timeout: float) -> ToolOutcome:
        # Shield is essential: cancelling a queued future could skip cleanup.
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self.future)), timeout)


class WorkerPool:
    def __init__(self, max_workers: int = 2):
        if type(max_workers) is not int or not 1 <= max_workers <= 2:
            raise ValueError("One or two workers are supported")
        self._slots = BoundedSemaphore(max_workers)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="agent-ml")

    def submit(self, context: TrustedImageContext | OCRObservation, handler, arguments, recognized) -> WorkHandle | None:
        retained = isinstance(context, OCRObservation)
        if retained and handler is not check_expiry:
            raise ValueError("Only expiry can consume retained OCR")
        if not self._slots.acquire(blocking=False):
            return None
        try:
            image = context if retained else context.acquire_image()
        except Exception:
            self._slots.release()
            raise
        abandoned = Event()

        def run():
            try:
                result = invoke(handler, image, arguments, recognized)
                return None if abandoned.is_set() else result
            finally:
                if not retained:
                    context.release_image()
                self._slots.release()

        try:
            return WorkHandle(self._executor.submit(run), abandoned)
        except Exception:
            if not retained:
                context.release_image()
            self._slots.release()
            raise

    def shutdown(self) -> None:
        """Trusted lifecycle hook; waits for actual completion, never from an async route."""
        self._executor.shutdown(wait=True)


# All ordinary engine instances share this process-wide bound. Threads start lazily.
SHARED_WORKERS = WorkerPool()
