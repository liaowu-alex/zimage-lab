"""Concurrency control for GPU inference: semaphore + lock."""

import asyncio


class RequestQueue:
    """Manages request concurrency for a single-GPU inference server.

    - semaphore: limits how many requests can wait simultaneously.
      Requests beyond this are immediately rejected with 429.
    - lock: ensures only one inference runs on GPU at a time.
    """

    def __init__(self, max_size: int = 5):
        self.max_size = max_size
        self.semaphore = asyncio.Semaphore(max_size)
        self.lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        """Non-blocking acquire. Returns False immediately if queue is full."""
        if self.semaphore.locked():
            return False
        await self.semaphore.acquire()
        return True

    def release(self):
        """Release the semaphore after inference completes."""
        self.semaphore.release()
