"""Try changes to a setup one at a time, keep those that help, and write down what each one did."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from .config import Settings
from .experiment import METRICS, ExperimentResult, _without_unused, experiment_id
from .registry import stand_in_reranker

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


class OutsidePool(ValueError):
    """A result cannot be judged, because it found passages that nobody labelled."""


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


def _row(cells: Sequence[str]) -> str:
    clean = (" ".join(c.replace("|", "/").split()) for c in cells)
    return f"| {' | '.join(clean)} |"


def write_log(path: Path, run: str, decisions: Sequence[Decision], date: str) -> int:
    """Add a row for each decision that has none for this run, and return how many that was.

    A row is known by all it says but its date, so a run that is read again adds nothing.
    """
    header = [_TITLE, "", _row(_COLUMNS), _row(["---"] * len(_COLUMNS))]
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else header
    if lines[: len(header)] != header:
        raise ValueError(f"{path} is not an iteration log, so nothing was written to it")
    there = {line.split(" | ", 1)[-1] for line in lines[len(header) :]}
    new = []
    for d in decisions:
        row = _row(
            [
                date,
                run,
                f"{d.change}, on {d.setup_before}",
                d.reason,
                figures(d.before),
                figures(d.after),
                figures(d.delta, "+.4f"),
                "yes" if d.kept else "no",
            ]
        )
        if (rest := row.split(" | ", 1)[-1]) not in there:
            there.add(rest)
            new.append(row)
    if new or not path.exists():
        while lines[-1] == "":
            lines.pop()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join([*lines, *new]) + "\n", encoding="utf-8", newline="\n")
    return len(new)
