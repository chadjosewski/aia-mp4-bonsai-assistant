"""Saving files whole, and taking turns with whatever else is using one."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

REPLACE_WAIT_S = 5  # how long to wait for a file that something else has open
_LOCK_WAIT_S = 30


if os.name == "nt":
    import msvcrt

    def _lock(file: IO) -> None:
        deadline = time.monotonic() + _LOCK_WAIT_S
        while True:
            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.01)

    def _unlock(file: IO) -> None:
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(file: IO) -> None:
        fcntl.flock(file, fcntl.LOCK_EX)

    def _unlock(file: IO) -> None:
        fcntl.flock(file, fcntl.LOCK_UN)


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
    save_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written aside and renamed, so an interrupted run cannot lose what is already paid for.
    partial = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        partial.write_text(text, encoding="utf-8", newline="\n")
        retried(lambda: os.replace(partial, path))
    finally:
        partial.unlink(missing_ok=True)  # still there only if it was not saved


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Alone with the file among all that lock it, in this process and others.

    What is locked is a file beside it, because the file itself is replaced when it is saved.
    """
    with path.with_name(f"{path.name}.lock").open("a+b") as file:
        _lock(file)
        try:
            yield
        finally:
            _unlock(file)
