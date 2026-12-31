"""Compare two runs of the same setup."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

from .experiment import METRICS, SINGLE_FACT_METRICS, ExperimentResult, check_models, load_result
from .registry import has_llm_reranker

TOLERANCE = 0.05  # how far a metric may move when the same setup is run again


class Change(NamedTuple):
    metric: str
    first: float
    second: float
    relative: float  # to the first
    passed: bool


class Repeat(NamedTuple):
    passed: bool
    changes: list[Change]
    # Passages in the second run's first 5 places that nobody labelled. They count as not relevant,
    # so its figures may be too low.
    outside_pool: int


def _figures(path: Path, result: ExperimentResult, with_facts: bool) -> dict[str, float]:
    """Every metric of the result, or an error: one that is missing must not pass unseen."""
    figures, expected = dict(result.metrics), list(METRICS)
    if with_facts:
        if result.single_facts is None:
            raise ValueError(f"{path} has no single facts, and the other result has")
        figures |= {f"single facts {k}": v for k, v in result.single_facts.metrics.items()}
        expected += [f"single facts {name}" for name in SINGLE_FACT_METRICS]
    if missing := [name for name in expected if name not in figures]:
        raise ValueError(f"{path} has no {', '.join(missing)}")
    if unknown := [name for name in figures if name not in expected]:
        raise ValueError(f"{path} has an unknown {', '.join(unknown)}")
    return figures


def compare_repeats(first: Path, second: Path, tolerance: float = TOLERANCE) -> Repeat:
    """Whether every metric of a repeated run is within `tolerance` of the first run's.

    Times are left out: they are not a measure of what was found. Runs of two revisions of a model
    are not compared, nor is a second run that did not ask a GPT reranker again.
    """
    one, two = load_result(first), load_result(second)
    if (one.experiment_id, one.half, one.made_from) != (
        two.experiment_id,
        two.half,
        two.made_from,
    ):
        raise ValueError(f"{first} and {second} are not two runs of the same setup and inputs")
    if has_llm_reranker(two.config) and two.saved_replies != 0:
        raise ValueError(
            f"{second} does not show that {two.config.reranker.model} was asked again for every "
            "search, so it is no repeat: run evaluate.py with --fresh-replies, in a new folder"
        )
    check_models(one, two)
    with_facts = bool(one.single_facts or two.single_facts)
    before, after = _figures(first, one, with_facts), _figures(second, two, with_facts)
    changes = []
    for name, a in before.items():
        b = after[name]
        relative = abs(b - a) / a if a else (float("inf") if b else 0.0)
        # The margin is for rounding: 0.80 to 0.84 is 5%, and not a hair more.
        changes.append(Change(name, a, b, relative, relative <= tolerance + 1e-9))
    return Repeat(all(c.passed for c in changes), changes, two.outside_pool)
