"""Tests for request queue concurrency control."""

import asyncio

import pytest

from app.queue import RequestQueue


@pytest.mark.asyncio
async def test_semaphore_allows_up_to_max():
    """Semaphore should allow MAX_QUEUE_SIZE concurrent holders."""
    q = RequestQueue(max_size=3)
    acquired = []

    async def acquire_release(idx):
        async with q.semaphore:
            acquired.append(idx)
            await asyncio.sleep(0.01)

    await asyncio.gather(*(acquire_release(i) for i in range(3)))
    assert len(acquired) == 3


@pytest.mark.asyncio
async def test_semaphore_rejects_overflow():
    """6th acquire attempt should return False."""
    q = RequestQueue(max_size=5)
    holders = [q.semaphore.acquire() for _ in range(5)]
    await asyncio.gather(*holders)

    assert await q.try_acquire() is False

    # Cleanup
    for _ in range(5):
        q.semaphore.release()


@pytest.mark.asyncio
async def test_lock_is_mutually_exclusive():
    """Only one task should hold the lock at a time."""
    q = RequestQueue(max_size=5)
    concurrent_count = 0
    max_concurrent = 0

    async def critical_section():
        nonlocal concurrent_count, max_concurrent
        async with q.lock:
            concurrent_count += 1
            max_concurrent = max(max_concurrent, concurrent_count)
            await asyncio.sleep(0.02)
            concurrent_count -= 1

    await asyncio.gather(*(critical_section() for _ in range(5)))
    assert max_concurrent == 1
