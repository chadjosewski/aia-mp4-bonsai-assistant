"""A sheet on which the author scores some answers blind, to check the judge against.

Only answers that the model scored are drawn, because a rule settles the others.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from uuid import UUID

from .answers import AnswerFile, restore
from .judge import CRITERIA, ScoreFile, Scores, _cited
from .questions import BroadQuestion
from .schemas import Chunk
from .spotcheck import numbered, read_workbook, refuse_existing, save_workbook

ANSWERS = 20
SEED = 41
_NUMBER, _QUESTION, _REFERENCE, _POINTS = "No.", "Question", "Reference answer", "Key points"
_ANSWER, _PASSAGES, _ID = "Answer to score", "Passages it cites", "Question ID"
COLUMNS = {name: f"{name.replace('_', ' ').capitalize()} (1 to 5)" for name in CRITERIA}
_RULES = {
    "relevance": "Does the answer address what was asked? 5 is best.",
    "accuracy": "Is what it says true, by the reference answer and the cited passages? 5 is best.",
    "completeness": "How much of the key points does it state? 5 is all of them.",
    "citation_quality": "Do the cited passages support what they are cited for? Go by them only.",
}
_WIDTHS = {_NUMBER: 6, _QUESTION: 35, _REFERENCE: 45, _POINTS: 45, _ANSWER: 60, _PASSAGES: 80,
           **dict.fromkeys(COLUMNS.values(), 14), _ID: 12}  # fmt: skip


def _draw(scores: ScoreFile, n: int, seed: int) -> dict[str, Scores]:
    """The answers of the sheet in its order, each with the model's scores.

    Taken in turn from each level of the model's mean score, lowest first, so that rare levels are
    in it. Drawn again to read a sheet, so that the sheet need not say anything about the scores.
    """
    if scores.asked != "tune":
        raise ValueError("a sheet is only made from the tuning half")
    if scores.averages is None or scores.averages.scored < scores.averages.answers:
        raise ValueError("some answers have no scores yet: finish that first, or the draw changes")
    judged = {s.id: s.score for s in scores.scores if s.source == "model"}
    if n < 1 or len(judged) < n:
        raise ValueError(f"the model scored {len(judged)} answers, and {n} are to be drawn")
    levels = defaultdict(list)
    for ident in sorted(judged):
        levels[sum(judged[ident].values()) // len(CRITERIA)].append(ident)
    draw = random.Random(f"{seed}/draw")
    waiting = [draw.sample(levels[level], len(levels[level])) for level in sorted(levels)]
    chosen: list[str] = []
    while len(chosen) < n:
        chosen += [level.pop() for level in waiting if level][: n - len(chosen)]
    # Sorted before it is shuffled: the order then depends on which answers these are, and not on
    # what the model gave each one.
    chosen.sort()
    random.Random(f"{seed}/order").shuffle(chosen)
    return {ident: judged[ident] for ident in chosen}


def write_answer_sheet(
    path: Path,
    scores: ScoreFile,
    answers: AnswerFile,
    questions: Sequence[BroadQuestion],
    chunks: Mapping[UUID, Chunk],
    n: int = ANSWERS,
    seed: int = SEED,
) -> None:
    """Write `n` answers to score, with what the model was shown and no sign of what it gave."""
    refuse_existing(path)
    asked = {q.id: q for q in questions}
    given = {a.id: a for a in answers.answers}
    rows = []
    for number, ident in enumerate(_draw(scores, n, seed), 1):
        question = asked[ident]
        response = restore(given[ident], question.question, chunks)
        passages = (f"[{at}] {c.content}" for at, c in _cited(response).items())
        rows.append(
            {
                _NUMBER: number,
                _QUESTION: question.question,
                _REFERENCE: question.answer,
                _POINTS: numbered(p.text for p in question.key_points),
                _ANSWER: response.answer,
                _PASSAGES: "\n\n".join(passages),
                **dict.fromkeys(COLUMNS.values()),
                _ID: ident,
            }
        )
    rules = {COLUMNS[name]: rule for name, rule in _RULES.items()}
    save_workbook(path, "Answers", rows, _WIDTHS, rules, "12345")


def read_answer_sheet(
    path: Path, scores: ScoreFile, n: int = ANSWERS, seed: int = SEED
) -> tuple[dict[str, Scores], dict[str, Scores]]:
    """The model's scores and the author's for the answers of a filled sheet, by question id.

    Give the scores, `n` and `seed` that the sheet was written with. A cell that is not a whole
    number from 1 to 5 is an error, as is a row that is missing or was not drawn.
    """
    rows = read_workbook(path, _WIDTHS)
    drawn = _draw(scores, n, seed)
    if sorted(str(r[_ID]) for r in rows) != sorted(drawn):
        raise ValueError(f"{path} does not hold exactly the {n} answers drawn from these scores")
    given = {r[_ID]: {name: _whole(r[COLUMNS[name]]) for name in CRITERIA} for r in rows}
    if unclear := [
        f"No. {r[_NUMBER]} ({', '.join(COLUMNS[c] for c in CRITERIA if given[r[_ID]][c] is None)})"
        for r in rows
        if None in given[r[_ID]].values()
    ]:
        raise ValueError(f"{path} needs a whole number from 1 to 5 in {'; '.join(unclear)}")
    return drawn, {ident: Scores(**given[ident]) for ident in drawn}


def _whole(cell: object) -> int | None:
    """A cell as a score, or None. Excel may keep a number as 4, 4.0 or the text "4"."""
    if isinstance(cell, bool):
        return None
    try:
        value = float(str(cell).strip())
    except ValueError:
        return None
    return int(value) if value in range(1, 6) else None
