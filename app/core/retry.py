import asyncio
import random
from typing import Callable, Awaitable, TypeVar

T = TypeVar("T")

def _backoff_delay(attempt: int, base: float, max_delay: float) -> float:
    # attempt: 0-based retry attempt
    # exponential backoff with jitter
    exp = base * (2 ** attempt)
    jitter = random.uniform(0, base)
    return min(max_delay, exp + jitter)

async def retry_async(
    fn: Callable[[], Awaitable[T]],
    *,
    retries: int,
    base: float,
    max_delay: float,
    is_retryable: Callable[[Exception], bool],
) -> T:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):  # attempts = 1 + retries
        try:
            return await fn()
        except Exception as e:
            last_exc = e
            if attempt == retries or not is_retryable(e):
                raise
            delay = _backoff_delay(attempt, base, max_delay)
            await asyncio.sleep(delay)
    raise last_exc  # should never hit
