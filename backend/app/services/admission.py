"""Process-wide, non-blocking admission control for shared native ML resources.

Bounds native OCR and YOLO inference across legacy POST /api/v1/analyze and all
in-process agent Runtime instances without introducing waiting queues or nested
lock acquisitions. NativeAdmission._lock is strictly a leaf lock.
"""

from threading import Condition, Lock
from time import monotonic
from typing import Literal

NativeResource = Literal["ocr", "detection"]
AdmissionSource = Literal["legacy", "agent"]

MAX_OCR_CONCURRENCY = 2
MAX_LEGACY_OCR_CONCURRENCY = 1
MAX_DETECTION_CONCURRENCY = 1
MAX_LEGACY_DETECTION_CONCURRENCY = 1
LEGACY_WAIT_SECONDS = 0.05
MAX_LEGACY_WAITERS = 4


class AdmissionPermit:
    """One-shot lease for a single admitted native inference."""

    __slots__ = ("_owner", "resource", "source", "_released")

    def __init__(self, owner: "NativeAdmission", resource: NativeResource, source: AdmissionSource):
        self._owner = owner
        self.resource = resource
        self.source = source
        self._released = False

    def release(self) -> None:
        self._owner._release(self)


class NativeAdmission:
    """Per-resource concurrency limits with legacy starvation protection and bounded wait."""

    def __init__(
        self,
        *,
        ocr_limit: int = MAX_OCR_CONCURRENCY,
        legacy_ocr_limit: int = MAX_LEGACY_OCR_CONCURRENCY,
        detection_limit: int = MAX_DETECTION_CONCURRENCY,
        legacy_detection_limit: int = MAX_LEGACY_DETECTION_CONCURRENCY,
    ):
        if not (1 <= legacy_ocr_limit <= ocr_limit):
            raise ValueError("Invalid OCR admission limits")
        if not (1 <= legacy_detection_limit <= detection_limit):
            raise ValueError("Invalid detection admission limits")
        self._lock = Lock()
        self._conds: dict[NativeResource, Condition] = {
            "ocr": Condition(self._lock),
            "detection": Condition(self._lock),
        }
        self._limits: dict[NativeResource, int] = {
            "ocr": ocr_limit,
            "detection": detection_limit,
        }
        self._legacy_limits: dict[NativeResource, int] = {
            "ocr": legacy_ocr_limit,
            "detection": legacy_detection_limit,
        }
        self._active: dict[NativeResource, int] = {"ocr": 0, "detection": 0}
        self._legacy_active: dict[NativeResource, int] = {"ocr": 0, "detection": 0}
        self._waiters: dict[NativeResource, int] = {"ocr": 0, "detection": 0}

    def _can_admit_locked(self, resource: NativeResource, source: AdmissionSource) -> bool:
        if self._active[resource] >= self._limits[resource]:
            return False
        if source == "legacy" and self._legacy_active[resource] >= self._legacy_limits[resource]:
            return False
        return True

    def _grant_locked(self, resource: NativeResource, source: AdmissionSource) -> AdmissionPermit:
        self._active[resource] += 1
        if source == "legacy":
            self._legacy_active[resource] += 1
        return AdmissionPermit(self, resource, source)

    def try_acquire(
        self, resource: NativeResource, *, source: AdmissionSource
    ) -> AdmissionPermit | None:
        with self._lock:
            if not self._can_admit_locked(resource, source):
                return None
            return self._grant_locked(resource, source)

    def acquire_bounded(
        self,
        resource: NativeResource,
        *,
        source: AdmissionSource,
        timeout: float = LEGACY_WAIT_SECONDS,
        max_waiters: int = MAX_LEGACY_WAITERS,
    ) -> AdmissionPermit | None:
        """Acquire a permit with a strictly bounded waiter count and timeout."""
        cond = self._conds[resource]
        with cond:
            if self._can_admit_locked(resource, source):
                return self._grant_locked(resource, source)
            if timeout <= 0 or self._waiters[resource] >= max_waiters:
                return None
            deadline = monotonic() + timeout
            self._waiters[resource] += 1
            try:
                while not self._can_admit_locked(resource, source):
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        return None
                    cond.wait(remaining)
                return self._grant_locked(resource, source)
            finally:
                self._waiters[resource] -= 1

    def _release(self, permit: AdmissionPermit) -> None:
        cond = self._conds[permit.resource]
        with cond:
            if permit._released:
                return
            permit._released = True
            self._active[permit.resource] -= 1
            if permit.source == "legacy":
                self._legacy_active[permit.resource] -= 1
            cond.notify_all()

    def snapshot(self) -> dict[NativeResource, dict[str, int]]:
        with self._lock:
            return {
                resource: {
                    "active": self._active[resource],
                    "legacy_active": self._legacy_active[resource],
                    "limit": self._limits[resource],
                    "legacy_limit": self._legacy_limits[resource],
                }
                for resource in ("ocr", "detection")
            }


NATIVE_ADMISSION = NativeAdmission()
