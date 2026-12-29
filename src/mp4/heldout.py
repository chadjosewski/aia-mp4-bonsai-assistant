"""Score one setup on the held-out half, once, and keep a list of when that was done."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

from .config import Settings
from .experiment import ExperimentResult, experiment_id, run
from .files import locked, retried, save_json
from .inputs import Inputs
from .relevance import _relevant, judged_ids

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
    the questions are asked, so that one that breaks off counts too. A repeat needs `force` and a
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
