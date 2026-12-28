"""File operations that wait for whatever else is holding the file."""

from __future__ import annotations

import time
from collections.abc import Callable

REPLACE_WAIT_S = 5  # how long to wait for a file that something else has open


def retried[T](action: Callable[[], T]) -> T:
    """Run a file operation, trying again while something else holds the file.

    Windows refuses to replace a file that is open, as it may briefly be in a virus scanner.
    """
    deadline, pause = time.monotonic() + REPLACE_WAIT_S, 0.001
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(pause)
            pause = min(2 * pause, 0.05)
