"""Bound native work without releasing capacity on response timeout.

No waiting queue is exposed: acquire a slot before submitting. A timed-out or
cancelled await abandons its result, not its underlying synchronous operation.
Shutdown rejects new submissions immediately, cancels any queued futures while
releasing their leases, and tracks outstanding native calls until drained.
Note: ThreadPoolExecutor.shutdown(wait=False) cannot forcibly terminate an
already-running native C/C++ call; permanently hung calls require process recovery.
"""

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore, Event, Lock

from ..services.admission import NATIVE_ADMISSION, NativeAdmission, NativeResource
from .execution_models import OCRObservation, ToolOutcome
from .image_context import TrustedImageContext
from .tools.vision import check_expiry, detect_objects, invoke, read_text

_HANDLER_RESOURCE: dict[object, NativeResource] = {
    read_text: "ocr",
    detect_objects: "detection",
}


@dataclass(repr=False)
class WorkHandle:
    future: Future
    abandoned: Event

    async def wait(self, timeout: float) -> ToolOutcome:
        # Shield is essential: cancelling a queued future could skip cleanup.
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(self.future)), timeout)


class WorkerPool:
    def __init__(self, max_workers: int = 2, *, admission: NativeAdmission | None = None):
        if type(max_workers) is not int or not 1 <= max_workers <= 2:
            raise ValueError("One or two workers are supported")
        self._max_workers = max_workers
        self._admission = admission if admission is not None else NATIVE_ADMISSION
        self._slots = BoundedSemaphore(max_workers)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="agent-ml")
        self._lock = Lock()
        self._closed = False
        self._outstanding = 0
        self._drained = Event()
        self._drained.set()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def outstanding(self) -> int:
        with self._lock:
            return self._outstanding

    @property
    def drained(self) -> bool:
        with self._lock:
            return self._closed and self._outstanding == 0

    def wait_drained(self, timeout: float | None = None) -> bool:
        """Wait until all submitted native work has released its leases."""
        return self._drained.wait(timeout)

    def submit(self, context: TrustedImageContext | OCRObservation, handler, arguments, recognized) -> WorkHandle | None:
        retained = isinstance(context, OCRObservation)
        if retained and handler is not check_expiry:
            raise ValueError("Only expiry can consume retained OCR")
        abandoned = Event()
        released = False
        permit = None
        resource = _HANDLER_RESOURCE.get(handler)

        def finish_lease() -> None:
            nonlocal released
            with self._lock:
                if released:
                    return
                released = True
                self._outstanding -= 1
                if self._outstanding == 0:
                    self._drained.set()
            if not retained:
                context.release_image()
            if permit is not None:
                permit.release()
            self._slots.release()

        with self._lock:
            if self._closed:
                return None
            if not self._slots.acquire(blocking=False):
                return None
            if resource is not None:
                permit = self._admission.try_acquire(resource, source="agent")
                if permit is None:
                    self._slots.release()
                    return None
            try:
                image = context if retained else context.acquire_image()
            except Exception:
                if permit is not None:
                    permit.release()
                self._slots.release()
                raise
            self._outstanding += 1
            self._drained.clear()

            def run():
                try:
                    if abandoned.is_set():
                        return None
                    result = invoke(handler, image, arguments, recognized)
                    return None if abandoned.is_set() else result
                finally:
                    finish_lease()

            try:
                future = self._executor.submit(run)
            except Exception:
                failed = True
            else:
                failed = False

        if failed:
            finish_lease()
            raise RuntimeError("Worker submission failed")

        # Register outside self._lock so immediate callback invocation never deadlocks.
        future.add_done_callback(lambda _: finish_lease())
        return WorkHandle(future, abandoned)

    def shutdown(self, *, wait: bool = True, cancel_futures: bool = True) -> bool:
        """Idempotently reject new work and retire the executor.

        Returns True if all outstanding native work has already drained.
        Never pass wait=True from an async route handler.
        """
        with self._lock:
            self._closed = True
        # Call executor.shutdown outside self._lock so cancel_futures callbacks can release leases.
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)
        return self.drained


# Fallback pool for direct internal B3/B4 callers outside an HTTP Runtime lifespan.
SHARED_WORKERS = WorkerPool()
