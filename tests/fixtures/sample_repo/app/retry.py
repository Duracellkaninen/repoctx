# Copyright 2026 Example. All rights reserved.
"""Retry helpers used by every client in the app."""

import functools
import time

DEFAULT_ATTEMPTS = 3
BACKOFF_BY_NAME = {
    "none": 0,
    "linear": 1,
}


# Raised when every attempt failed.
class RetryError(Exception):
    pass


class RetryPolicy:
    """How often to retry, and how long to wait."""

    attempts: int = DEFAULT_ATTEMPTS

    def __init__(self, attempts: int, backoff_ms: int) -> None:
        self.attempts = attempts
        self.backoff_ms = backoff_ms

    @property
    def total_wait_ms(self) -> int:
        return self.attempts * self.backoff_ms

    # Waits longer after every failure.
    def wait(
        self,
        attempt: int,
    ) -> None:
        time.sleep(attempt * self.backoff_ms / 1000)

    class Stats:
        def record(self, ok: bool) -> None:
            self.ok = ok


@functools.cache
def default_policy() -> RetryPolicy:
    def unused_inner():
        return None

    return RetryPolicy(DEFAULT_ATTEMPTS, 100)


async def fetch_with_retry(client, url):
    policy = default_policy()
    for attempt in range(policy.attempts):
        policy.wait(attempt)
    raise RetryError(url)
