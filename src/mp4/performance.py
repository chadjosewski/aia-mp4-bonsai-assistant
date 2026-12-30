"""How long a setup takes, and how much memory and disk it needs."""

from __future__ import annotations

import ctypes
import os
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple, Self

from pydantic import BaseModel

from .answer import AnswerError, answer
from .base import BaseLLM
from .llm import BadReply, LLMError, Refused
from .pipeline import Pipeline
from .rerank import UnusableOrder


class Spread(BaseModel):
    mean: float
    median: float
    worst: float

    @classmethod
    def of(cls, values: Sequence[float]) -> Self:
        return cls(
            mean=statistics.mean(values), median=statistics.median(values), worst=max(values)
        )


class Times(NamedTuple):
    """Seconds for each question."""

    retrieval: list[float]
    answer: list[float]  # all that is not retrieval, a second attempt included
    failed: int  # questions that got no answer; the time they took is in the lists

    @property
    def total(self) -> list[float]:
        return [r + a for r, a in zip(self.retrieval, self.answer, strict=True)]


class _TimedSearch:
    """A pipeline that says how long its last search took."""

    def __init__(self, pipeline: Pipeline):
        self._pipeline, self.seconds = pipeline, 0.0

    def retrieve(self, query: str, top_k: int | None = None):
        started = time.perf_counter()
        try:
            return self._pipeline.retrieve(query, top_k)
        finally:
            self.seconds = time.perf_counter() - started


def ask_all(questions: Sequence[str], pipeline: Pipeline, llm: BaseLLM) -> Times:
    """Answer each question as a user would have it answered. A service that fails stops it."""
    with suppress(UnusableOrder):  # it counts below, when the question's turn comes
        pipeline.retrieve(questions[0])  # the first query of all is slower
    search = _TimedSearch(pipeline)
    times = Times([], [], 0)
    for question in questions:
        started = time.perf_counter()
        try:
            answer(question, search, llm)
        except UnusableOrder:
            times = times._replace(failed=times.failed + 1)
        except AnswerError as error:
            cause = error.__cause__
            if isinstance(cause, LLMError) and not isinstance(cause, BadReply | Refused):
                raise cause from None  # its time would say nothing about the setup
            times = times._replace(failed=times.failed + 1)
        times.retrieval.append(search.seconds)
        times.answer.append(time.perf_counter() - started - search.seconds)
    return times


def index_bytes(pipeline: Pipeline) -> int:
    """The size of the index on disk."""
    with tempfile.TemporaryDirectory() as folder:
        pipeline.save(Path(folder))
        return sum(p.stat().st_size for p in Path(folder).iterdir())


# --- Memory


if os.name == "nt":
    from ctypes import wintypes

    class _Counters(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
        _fields_ = (
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        )

    def process_peak() -> int:
        """The most memory that this process has held at once, in bytes."""
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        read = kernel.K32GetProcessMemoryInfo
        read.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD)
        read.restype = wintypes.BOOL
        counters = _Counters(cb=ctypes.sizeof(_Counters))
        if not read(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize

else:
    import resource

    def process_peak() -> int:
        """The most memory that this process has held at once, in bytes."""
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else 1024 * peak  # macOS counts in bytes


def gpu_peaks() -> dict[str, int]:
    """The most memory that PyTorch has held on each NVIDIA GPU in this process, in bytes."""
    torch = sys.modules.get("torch")  # not loaded: no model has used one
    if torch is None or not torch.cuda.is_available():
        return {}
    return {
        f"cuda:{n} {torch.cuda.get_device_name(n)}": peak
        for n in range(torch.cuda.device_count())
        if (peak := torch.cuda.max_memory_reserved(n))
    }
