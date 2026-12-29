"""Saving files whole, and waiting for whatever else is holding one."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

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


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written aside and renamed, so an interrupted run cannot lose what is already paid for.
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        partial.write_text(text, encoding="utf-8", newline="\n")
        retried(lambda: os.replace(partial, path))
    finally:
        partial.unlink(missing_ok=True)  # still there only if it was not saved
