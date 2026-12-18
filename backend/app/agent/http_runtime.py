"""One serving loop owns admission, anonymous credentials and the B5 store."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from secrets import compare_digest, token_urlsafe
from time import monotonic

from .api_models import Created
from .images import SessionImage
from .sessions import Limits, MemorySessions, Owner, SessionError
from .workers import WorkerPool


class Runtime:
    def __init__(self, settings, *, clock=monotonic, workers: WorkerPool | None = None):
        self.credentials = {}
        self.limits = Limits()
        self.workers = workers if workers is not None else WorkerPool()
        self.sessions = MemorySessions(settings, self.limits, clock=clock,
                                       on_remove=lambda sid: self.credentials.pop(sid, None),
                                       workers=self.workers)
        self.active = set()
        self.ingress = 0
        self.preparing = 0
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-prepare")

    def close(self):
        self.sessions.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.workers.shutdown(wait=False, cancel_futures=True)

    def create(self):
        token = token_urlsafe(32)
        owner = Owner()
        state = self.sessions.create(owner)
        self.credentials[state.session_id] = (sha256(token.encode()).digest(), owner)
        return Created(session_id=state.session_id, token=token, revision=state.revision,
                       idle_seconds=self.limits.idle, lifetime_seconds=self.limits.lifetime,
                       evidence_seconds=self.limits.image_ttl, retry_seconds=self.limits.retry_ttl)

    def authenticate(self, token):
        self.sessions.cleanup()
        candidate = sha256(token.encode()).digest()
        for sid, (digest, owner) in self.credentials.items():
            if compare_digest(candidate, digest):
                return sid, owner
        raise SessionError("inaccessible")

    async def prepare(self, source, settings):
        # The worker owns the bounded in-memory upload until decoding really stops.
        if self.preparing >= 2:
            source.close()
            raise SessionError("capacity")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        try:
            worker = self.pool.submit(SessionImage.from_upload, source, settings)
        except Exception:
            source.close()
            raise
        # Upload and abandoned-image cleanup must survive event loop shutdown.
        worker.add_done_callback(lambda _: source.close())
        future = asyncio.wrap_future(worker)
        self.preparing += 1

        def finished(done):
            self.preparing -= 1
            if not done.cancelled():
                done.exception()  # Also observe failures after request cancellation.

        def discard(done):
            if not done.cancelled() and done.exception() is None:
                done.result().close()

        future.add_done_callback(finished)
        try:
            async with asyncio.timeout_at(deadline):
                image = await asyncio.shield(future)
                if loop.time() >= deadline:
                    raise TimeoutError
                return image
        except BaseException:
            worker.add_done_callback(discard)
            raise
