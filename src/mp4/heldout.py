"""Score one setup on the held-out half, once, and keep a list of when that was done."""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .config import Settings
from .experiment import ExperimentResult, OutsidePool, experiment_id, run
from .files import locked, retried, save_json
from .inputs import Inputs
from .pipeline import Pipeline
from .questions import BroadQuestion
from .registry import has_hosted_reranker
from .relevance import DEPTH, QuestionLabels, _relevant, judged_ids

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


class HeldOutUsed(ValueError):
    """The held-out half was scored before."""


def current_commit() -> str:
    """The commit that the code is at, ending in -dirty if tracked files were changed since."""
    command = ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40"]
    try:
        found = subprocess.run(
            [*command, "--exclude=*"], capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("a held-out run records its commit, and git did not give one") from error
    return found.stdout.strip()


def _listed(guard: Path) -> list[dict]:
    try:
        return json.loads(retried(lambda: guard.read_text(encoding="utf-8")))
    except FileNotFoundError as error:
        raise HeldOutUsed(
            f"{guard} is missing, so earlier runs are unknown: restore it from git"
        ) from error


def _record(guard: Path, earlier: list[dict], entry: dict) -> None:
    """Add the run to the list, unless another was added since `earlier` was read."""
    with locked(guard):
        listed = _listed(guard)
        if listed != earlier:
            raise HeldOutUsed(
                f"another held-out run was recorded in {guard} while this one was getting ready, so "
                "this one asked nothing"
            )
        save_json(guard, [*listed, entry])


def refuse_unscored(guard: Path, setup: str) -> None:
    """Refuse a setup whose search was not scored on the held-out half, so was not the one chosen."""
    if setup not in {entry["setup"] for entry in _listed(Path(guard))}:
        raise ValueError(
            f"{guard} has no held-out run of {setup}: only the setup that was scored on that half "
            "answers its questions"
        )


def _refuse_outside_pool(
    questions: Sequence[BroadQuestion], judged: Sequence[QuestionLabels], pipeline: Pipeline
) -> None:
    """Refuse while a passage that the figures look at was never labelled. It says nothing else."""
    pools = judged_ids(judged)
    outside = sum(
        r.chunk.id not in pools[q.id]
        for q in questions
        for r in pipeline.retrieve(q.question, DEPTH)  # as `run` asks, since MRR reads them all
    )
    if not outside:
        return
    settings = pipeline.settings
    command = (
        "scripts/make_labels.py PAPERS -q QUESTIONS -o LABELS --extend GRID --setup "
        f"{experiment_id(settings)} --half held_out --reason TEXT"
    )
    if judged[0].made_from["server"] == "reviewed":  # a model's verdicts would not mix with these
        search = " --paid-search" if has_hosted_reranker(settings) else ""
        how = (
            f"{command}{search} --to-review FILE, with a new FILE in cache/, because it holds the "
            f"questions. Then, with the verdicts of the same reviewers, {command}{search} "
            "--reviewed VERDICTS"
        )
    else:
        how = f"{command} --paid"
    raise OutsidePool(
        f"the search finds {outside} passages in its first {DEPTH} places, over all questions, "
        "that were never labelled. Label them first, with the grid file for GRID and a reason for "
        f"TEXT: {how}"
    )


def heldout(
    settings: Settings,
    force: bool = False,
    *,
    reason: str | None = None,
    inputs: Inputs,
    guard: Path,
    out: Path,
) -> ExperimentResult:
    """Score one setup on the held-out half, which is done once.

    `guard` lists every such run and is kept in the repository. A run is written there just before
    the questions are scored, so that one that breaks off counts too. Before that, a search that
    finds passages without a label is refused, and does not count: it shows no score. A repeat needs `force` and a
    reason, and is listed like the first.
    """
    guard = Path(guard)
    earlier = _listed(guard)
    reason = (reason or "").strip()
    if force and not reason:
        raise ValueError("a repeat of the held-out run needs a reason")
    if earlier and not force:
        last = earlier[-1]
        raise HeldOutUsed(
            f"the held-out half was scored on {last['date']} with {last['setup']}, at commit "
            f"{last['commit']}. It is meant to be scored once"
        )
    if inputs.stand_in:
        raise ValueError("the held-out half is not for a run without models")
    ident = experiment_id(settings)
    path = Path(out) / f"{ident}.held_out-{len(earlier) + 1}.json"
    if path.exists():
        raise HeldOutUsed(f"{path} exists, although {guard} does not list its run")
    inputs.refuse_unrunnable([settings])
    commit = current_commit()

    questions = inputs.questions("held_out")
    judged = inputs.labels([settings], "held_out", questions)[settings.chunker.kind]
    pipeline = inputs.pipeline(settings, judged)
    if has_hosted_reranker(settings):
        log.info(inputs.paid_note(1, len(questions)))
    _refuse_outside_pool(questions, judged, pipeline)
    # A search that fails, as a paid one can, should do so before the run is recorded.
    for fact in inputs.single_facts:
        pipeline.retrieve(fact.question, DEPTH)
    path.parent.mkdir(parents=True, exist_ok=True)  # so should a folder that cannot be made
    entry = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "setup": ident,
        "commit": commit,
        "forced_because": reason if force else None,
    }
    _record(guard, earlier, entry)
    result = run(
        settings,
        questions,
        _relevant(judged),
        "held_out",
        judged=judged_ids(judged),
        pipeline=pipeline,
        single_facts=inputs.single_facts,
        made_from=inputs.made_from(settings, questions, judged),
    )
    save_json(path, result.model_dump(mode="json"))
    return result
