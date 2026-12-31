"""Score one setup on the held-out half, once, and keep a list of when that was done.

The answers to that half are listed too, with the run that scored their search.
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path

from .config import Settings
from .experiment import ExperimentResult, OutsidePool, experiment_id, run
from .files import locked, retried, save_json
from .inputs import Inputs, settings_fingerprint
from .pipeline import Pipeline
from .questions import BroadQuestion
from .registry import has_hosted_reranker
from .relevance import DEPTH, QuestionLabels, _relevant, judged_ids

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


class HeldOutUsed(ValueError):
    """The held-out half was scored or answered before."""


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


def _scored(listed: Sequence[dict], guard: Path, settings: Settings) -> dict:
    """The last listed run with these settings, whose search was then the one that was chosen."""
    ident, fingerprint = experiment_id(settings), settings_fingerprint(settings)
    named = [entry for entry in listed if entry["setup"] == ident]
    if not named:
        raise ValueError(
            f"{guard} has no held-out run of {ident}: only the setup that was scored on that half "
            "answers its questions"
        )
    # The name leaves some settings out, such as how many passages an answer is written from.
    if not (same := [entry for entry in named if entry["settings"] == fingerprint]):
        raise ValueError(
            f"{guard} has a held-out run of {ident}, but with other settings than these: only what "
            "was scored on that half answers its questions"
        )
    return same[-1]


def refuse_unscored(guard: Path, settings: Settings) -> None:
    """Refuse settings that were not scored on the held-out half."""
    _scored(_listed(Path(guard)), guard, settings)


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
    finds passages without a label is refused, and does not count: it shows no score. A repeat needs
    `force` and a reason, and is listed like the first.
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
        "settings": settings_fingerprint(settings),
        "answers": [],  # each set of answers to the half that was made with these settings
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


# --- The answers to that half


def _name(path: Path) -> str:
    """The file as it is listed: without this computer's folders, if it is in the repository."""
    path = Path(path).resolve()
    return (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix()


def _is_new(
    listed: Sequence[dict], path: Path, made_from: Mapping[str, str], reason: str | None
) -> bool:
    """Whether these answers are not listed yet, which needs a reason if any others are.

    A file that was removed is not gone on with: its answers would be made a second time.
    """
    earlier = [answers for entry in listed for answers in entry["answers"]]
    now = _name(path), dict(made_from)
    if Path(path).exists() and now in [(a["file"], a["made_from"]) for a in earlier]:
        return False
    if earlier and not (reason or "").strip():
        last = earlier[-1]
        raise HeldOutUsed(
            f"the held-out half was answered on {last['date']}, in {last['file']}. If it is still "
            "there, that file can be finished with the prompt and the model it was started with. "
            "Other answers need --force with a reason, and are listed too"
        )
    return True


def refuse_answers(
    guard: Path,
    settings: Settings,
    path: Path,
    made_from: Mapping[str, str],
    reason: str | None = None,
) -> None:
    """Refuse to answer the held-out half with settings that were not scored on it, or, without a
    reason, a second time. `made_from` holds the fingerprints of the prompt and the model."""
    listed = _listed(Path(guard))
    _scored(listed, guard, settings)
    _is_new(listed, path, made_from, reason)


def record_answers(
    guard: Path,
    settings: Settings,
    path: Path,
    made_from: Mapping[str, str],
    reason: str | None = None,
    *,
    start: Callable[[], None],
) -> None:
    """List the answers with the run that scored their search, or refuse them as above.

    For just before the first question is asked, so that a set that breaks off is listed too. One
    that goes on is listed already. `start` makes the file that they go in, unless it is there. That
    comes first, because a file that cannot be made is no set of answers.
    """
    guard = Path(guard)
    with locked(guard):
        listed = _listed(guard)
        scored = _scored(listed, guard, settings)
        if not _is_new(listed, path, made_from, reason):
            return
        start()
        scored["answers"].append(
            {
                "date": datetime.now().astimezone().isoformat(timespec="seconds"),
                "commit": current_commit(),
                "file": _name(path),
                "made_from": dict(made_from),
                "forced_because": (reason or "").strip() or None,
            }
        )
        save_json(guard, listed)
