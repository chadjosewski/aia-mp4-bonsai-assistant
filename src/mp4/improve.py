"""Try changes to a setup one at a time, keep those that help, and write down what each one did."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from itertools import zip_longest
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .config import Settings, load_settings
from .experiment import (
    METRICS,
    ExperimentResult,
    OutsidePool,
    _without_unused,
    check_models,
    experiment_id,
)
from .files import save_text
from .registry import has_hosted_reranker, stand_in_reranker, with_stand_ins

# What a trial may change: the labels and the index stay the same then.
_SECTIONS = ("retriever", "reranker")
_NAMES = {"ndcg@5": "NDCG@5", "mrr": "MRR", "recall@5": "Recall@5", "precision@5": "Precision@5"}
_TITLE = "# Iteration log"
_COLUMNS = ("Date", "Run", "Change", "Reason", "Before", "After", "Delta", "Kept")


class Trial(BaseModel):
    model_config = ConfigDict(extra="forbid")

    change: dict[str, Any] = Field(min_length=1)  # "section.name" -> its new value
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    @field_validator("change")
    @classmethod
    def _only_the_search(cls, change: dict[str, Any]) -> dict[str, Any]:
        for key in change:
            section, _, name = key.partition(".")
            if section not in _SECTIONS or not name:
                raise ValueError(f"a trial changes the {' or the '.join(_SECTIONS)}, not {key!r}")
        return change


class _TrialFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trials: list[Trial] = Field(min_length=1)


class Decision(BaseModel):
    change: str
    reason: str
    setup_before: str
    setup_after: str
    before: dict[str, float]  # every target metric, as are the next two
    after: dict[str, float]
    delta: dict[str, float]
    kept: bool


def load_trials(path: Path) -> list[Trial]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return _TrialFile.model_validate(data).trials


def trials_with_stand_ins(trials: Sequence[Trial]) -> list[Trial]:
    """The trials with an offline stand-in for each reranker."""

    def swapped(trial: Trial) -> Trial:
        change = dict(trial.change)
        if "reranker.model" in change:
            change["reranker.model"] = stand_in_reranker(change["reranker.model"])
        return trial.model_copy(update={"change": change})

    return [swapped(t) for t in trials]


def with_change(settings: Settings, trial: Trial) -> Settings:
    sections: dict[str, dict] = {}
    for key, value in trial.change.items():
        section, _, name = key.partition(".")
        sections.setdefault(section, {})[name] = value
    return _without_unused(settings.changed(**sections), settings)


def reachable(base: Settings, trials: Sequence[Trial]) -> list[Settings]:
    """Every setup that the trials can score or keep, whichever of them are kept.

    Their results are what has to be labelled before the first trial is scored.
    """
    setups = [base]
    for trial in trials:
        setups += [s for s in [with_change(s, trial) for s in setups] if s not in setups]
    return list({experiment_id(s): s for s in setups}.values())


def paid_trials(grid: Sequence[Settings], trials: Sequence[Trial]) -> list[Trial]:
    """The trials that may search with a paid reranker, whichever setup is the best by then."""
    may_be_paid, found = any(map(has_hosted_reranker, grid)), []
    for trial in trials:
        if "reranker.model" in trial.change:
            paid = has_hosted_reranker(with_change(grid[0], trial))
        else:
            paid = may_be_paid
        may_be_paid |= paid
        found += [trial] * paid
    return found


# --- Deciding


def _refuse_incomparable(before: ExperimentResult, after: ExperimentResult) -> None:
    for result in (before, after):
        if result.half != "tune":
            raise ValueError(
                f"setups are never chosen on the held-out half: {result.experiment_id} is a "
                "result of it"
            )
        if result.outside_pool:
            raise OutsidePool(
                f"{result.experiment_id} has {result.outside_pool} passages in its first 5 places "
                "that were never labelled, so whether it is better cannot be told: extend the "
                "labels first, then score every setup again in a new folder"
            )
    different = [
        name
        for name in ("labels", "questions")
        if before.made_from.get(name) != after.made_from.get(name)
    ]
    if different:
        raise ValueError(
            f"{before.experiment_id} and {after.experiment_id} were scored with other "
            f"{' and '.join(different)}"
        )
    check_models(before, after)


def _is_better(after: dict[str, float], before: dict[str, float]) -> bool:
    # Rounded, so that two equal means that were summed in another order still tie.
    now, then = ([round(m[name], 9) for name in ("ndcg@5", "mrr")] for m in (after, before))
    return now > then


def _described(trial: Trial, before: Settings, after: Settings) -> str:
    def value(settings: Settings, key: str) -> object:
        section, _, name = key.partition(".")
        found = getattr(getattr(settings, section), name)
        return "none" if found is None else found

    values = {key: (value(before, key), value(after, key)) for key in trial.change}
    words = [
        f"{key} {new}" if old == new else f"{key} {old} to {new}"
        for key, (old, new) in values.items()
    ]
    nothing = all(old == new for old, new in values.values())
    return ", ".join(words) + (", as it was" if nothing else "")


def improve(
    base: ExperimentResult,
    trials: Sequence[Trial],
    score: Callable[[Settings], ExperimentResult],
) -> list[Decision]:
    """Try each change on the setup kept so far, and keep it only if it is better.

    Better is a higher NDCG@5, or the same with a higher MRR. A result with a passage in its first
    5 places that nobody labelled is refused, because that passage may be a relevant one.
    """
    _refuse_incomparable(base, base)
    best, decisions = base, []
    for trial in trials:
        result = score(with_change(best.config, trial))
        _refuse_incomparable(best, result)
        before, after = ({name: r.metrics[name] for name in METRICS} for r in (best, result))
        kept = _is_better(after, before)
        decisions.append(
            Decision(
                change=_described(trial, best.config, result.config),
                reason=trial.reason,
                setup_before=best.experiment_id,
                setup_after=result.experiment_id,
                before=before,
                after=after,
                delta={name: after[name] - before[name] for name in METRICS},
                kept=kept,
            )
        )
        if kept:
            best = result
    return decisions


def kept_setup(base: ExperimentResult, decisions: Sequence[Decision]) -> str:
    """The name of the setup that the trials end with."""
    return next((d.setup_after for d in reversed(decisions) if d.kept), base.experiment_id)


# --- The log


def figures(metrics: dict[str, float], form: str = ".4f") -> str:
    return ", ".join(f"{_NAMES[name]} {value:{form}}" for name, value in metrics.items())


def _clean(cell: str) -> str:
    return " ".join(cell.replace("|", "/").split())


def _row(cells: Sequence[str]) -> str:
    return f"| {' | '.join(map(_clean, cells))} |"


def _cells(run: str, d: Decision) -> list[str]:
    """A row of the log without its date."""
    return [
        run,
        f"{d.change}, on {d.setup_before}",
        d.reason,
        figures(d.before),
        figures(d.after),
        figures(d.delta, "+.4f"),
        "yes" if d.kept else "no",
    ]


_HEADER = [_TITLE, "", _row(_COLUMNS), _row(["---"] * len(_COLUMNS))]


def logged(path: Path, run: str) -> list[list[str]]:
    """The rows of one run, each without its date."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if lines[: len(_HEADER)] != _HEADER:
        raise ValueError("it is not an iteration log")
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")][1:]
        for line in lines[len(_HEADER) :]
    ]
    return [row for row in rows if row and row[0] == _clean(run)]


def log_difference(
    rows: Sequence[Sequence[str]], run: str, decisions: Sequence[Decision]
) -> str | None:
    """The first thing that a run's rows say otherwise than these decisions, or None."""
    # As `write_log` leaves them: a decision that says the same as an earlier one has no row.
    expected = dict.fromkeys(tuple(map(_clean, _cells(run, d))) for d in decisions)
    for n, (row, wanted) in enumerate(zip_longest(rows, expected), 1):
        if row is None:
            return f"it has no row for {wanted[1]!r}"
        if wanted is None:
            return f"its row {n} of the run is a trial that was not found again: {row[1]!r}"
        for column, said, found in zip_longest(_COLUMNS[1:], row, wanted, fillvalue=""):
            if said != found:
                return f"{column} in its row {n} of the run is {said!r}, and now {found!r}"
    return None


def write_log(path: Path, run: str, decisions: Sequence[Decision], date: str) -> int:
    """Add a row for each decision that has none for this run, and return how many that was.

    A row is known by all it says but its date, so a run that is read again adds nothing.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else _HEADER
    if lines[: len(_HEADER)] != _HEADER:
        raise ValueError(f"{path} is not an iteration log, so nothing was written to it")
    there = {line.split(" | ", 1)[-1] for line in lines[len(_HEADER) :]}
    new = []
    for d in decisions:
        row = _row([date, *_cells(run, d)])
        if (rest := row.split(" | ", 1)[-1]) not in there:
            there.add(rest)
            new.append(row)
    if new or not path.exists():
        text = "\n".join(lines).rstrip("\n")
        save_text(path, "\n".join([text, *new]) + "\n")
    return len(new)


# --- The setup that the trials end with


def write_final(
    path: Path,
    settings: Settings,
    *,
    base: Path,
    run: str,
    decisions: Sequence[Decision],
    replace: bool = False,
) -> None:
    """Write the setup as a grid of one, which the scripts that follow take as any grid.

    A kept weight or reranker is in no other grid file. `base` holds the settings that the grid
    of the run started from. A file that says something else is written over only with `replace`.
    """
    path = Path(path)
    start = load_settings(base)

    def sections_of(made: Settings) -> dict:
        found = {k: v for k, v in made.model_dump().items() if isinstance(v, dict)}
        if start.retriever.document_weight:  # else a weight of 0 is left out, as in a dump
            found["retriever"].setdefault("document_weight", 0.0)
        return found

    # As a grid reads it back: what the search does not use is as in the base file.
    given = _without_unused(start.changed(**sections_of(settings)), start)
    # A run without models names a stand-in even for a model that its search does not use.
    if given != settings and with_stand_ins([given]) != [settings]:
        raise ValueError(
            f"a grid file cannot give {experiment_id(settings)} back as it was scored: it holds "
            "a value that this kind of search does not use, or another top_k than the grid's base"
        )
    sections = sections_of(given)
    try:
        from_here = Path(os.path.relpath(base, path.parent)).as_posix()
    except ValueError:  # another drive, on Windows
        from_here = Path(base).resolve().as_posix()
    vary = {
        f"{s}.{name}": [value] for s, values in sections.items() for name, value in values.items()
    }
    head = [
        "The setup that the improvement loop ended with, as a grid of this one setup.",
        "Written by scripts/evaluate.py from a run's saved results. Do not edit.",
        f"Run: {run}",
        f"Setup: {experiment_id(settings)}",
        "Decisions:",
        *(
            f"  {n}. {'kept' if d.kept else 'dropped'}: {d.change}, on {d.setup_before}"
            for n, d in enumerate(decisions, 1)
        ),
    ]
    text = "".join(f"# {line}\n" for line in head) + yaml.safe_dump(
        {"base": from_here, "vary": vary}, sort_keys=False
    )
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return
        if not replace:
            raise ValueError(
                f"{path} is of another run or other decisions, and was left as it is: add "
                "--replace-final to write over it"
            )
    save_text(path, text)
