"""A sheet on which the author scores some answers blind, to check the judge against.

From the tuning half only answers that the model scored are drawn, because a rule settles the
others, and some from each level of its scores. That checks the model well, but the means read too
low. From the held-out half they are drawn at random from all that there are, so that the author's
mean stands for the half.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel

from .answers import AnswerFile, restore
from .files import save_json
from .judge import CRITERIA, ScoreFile, Scores, _cited, answer_hash
from .questions import BroadQuestion
from .schemas import Chunk
from .spotcheck import numbered, printable, read_workbook, refuse_existing, save_workbook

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


def sheet_ids(paths: Iterable[Path]) -> set[str]:
    """The ids of the questions that are on these sheets, filled or not."""
    return {str(row[_ID]) for path in paths for row in read_workbook(path, [_ID])}


def _draw(scores: ScoreFile, n: int, seed: int, leave_out: AbstractSet[str]) -> dict[str, Scores]:
    """The answers of the sheet in its order, each with the judge's scores.

    Drawn again to read a sheet, so that the sheet need not say anything about the scores.
    """
    if scores.averages is None or scores.averages.scored < scores.averages.answers:
        raise ValueError("some answers have no scores yet: finish that first, or the draw changes")
    whole_half = scores.asked == "held_out"
    judged = {
        s.id: s.score
        for s in scores.scores
        if s.id not in leave_out
        # A declined answer can be scored as it is shown. A failed one has nothing to show.
        and (s.source != "failed" if whole_half else s.source == "model")
    }
    if n < 1 or len(judged) < n:
        raise ValueError(
            f"{len(judged)} answers remain that can be drawn and that no earlier sheet has, and "
            f"{n} are needed"
        )
    draw = random.Random(f"{seed}/draw")
    chosen = draw.sample(sorted(judged), n) if whole_half else _from_each_level(judged, n, draw)
    # Sorted before it is shuffled: the order then depends on which answers these are, and not on
    # what the model gave each one.
    chosen.sort()
    random.Random(f"{seed}/order").shuffle(chosen)
    return {ident: judged[ident] for ident in chosen}


def _from_each_level(judged: Mapping[str, Scores], n: int, draw: random.Random) -> list[str]:
    """Taken in turn from each level of the model's mean score, lowest first, so that rare levels
    are in it."""
    levels = defaultdict(list)
    for ident in sorted(judged):
        levels[sum(judged[ident].values()) // len(CRITERIA)].append(ident)
    waiting = [draw.sample(levels[level], len(levels[level])) for level in sorted(levels)]
    chosen: list[str] = []
    while len(chosen) < n:
        chosen += [level.pop() for level in waiting if level][: n - len(chosen)]
    return chosen


def write_answer_sheet(
    path: Path,
    scores: ScoreFile,
    answers: AnswerFile,
    questions: Sequence[BroadQuestion],
    chunks: Mapping[UUID, Chunk],
    n: int = ANSWERS,
    seed: int = SEED,
    leave_out: AbstractSet[str] = frozenset(),
) -> None:
    """Write `n` answers to score, with what the model was shown and no sign of what it gave.

    `leave_out` holds the ids of questions that are on earlier sheets.
    """
    refuse_existing(path)
    asked = {q.id: q for q in questions}
    given = {a.id: a for a in answers.answers}
    rows = []
    for number, ident in enumerate(_draw(scores, n, seed, leave_out), 1):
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
                _PASSAGES: "\n\n".join(passages) or "(none)",
                **dict.fromkeys(COLUMNS.values()),
                _ID: ident,
            }
        )
    rules = {COLUMNS[name]: rule for name, rule in _RULES.items()}
    save_workbook(path, "Answers", rows, _WIDTHS, rules, "12345")


def read_answer_sheet(
    path: Path,
    scores: ScoreFile,
    answers: AnswerFile,
    n: int = ANSWERS,
    seed: int = SEED,
    leave_out: AbstractSet[str] = frozenset(),
) -> tuple[dict[str, Scores], dict[str, Scores]]:
    """The judge's scores and the author's for the answers of a filled sheet, by question id.

    Give what the sheet was written with. A cell that is not a whole number from 1 to 5 is an
    error, as is a row that is missing or was not drawn, or an answer that is not the one scored.
    """
    _refuse_other_answers(scores, answers)
    rows = read_workbook(path, _WIDTHS)
    if again := sorted({str(r[_ID]) for r in rows} & leave_out):
        raise ValueError(
            f"{path} has {len(again)} answers that are on an earlier sheet: {', '.join(again)}"
        )
    drawn = _draw(scores, n, seed, leave_out)
    if sorted(str(r[_ID]) for r in rows) != sorted(drawn):
        raise ValueError(
            f"{path} does not hold exactly the {n} answers drawn from these scores. If it was made "
            "with an earlier sheet left out, name that earlier sheet again"
        )
    texts = {a.id: _collapsed(a.answer) for a in answers.answers}
    if other := [str(r[_ID]) for r in rows if _collapsed(str(r[_ANSWER])) != texts[r[_ID]]]:
        raise ValueError(f"{path} shows another answer than the one saved for {', '.join(other)}")
    given = {r[_ID]: {name: _whole(r[COLUMNS[name]]) for name in CRITERIA} for r in rows}
    if unclear := [
        f"No. {r[_NUMBER]} ({', '.join(COLUMNS[c] for c in CRITERIA if given[r[_ID]][c] is None)})"
        for r in rows
        if None in given[r[_ID]].values()
    ]:
        raise ValueError(f"{path} needs a whole number from 1 to 5 in {'; '.join(unclear)}")
    return drawn, {ident: Scores(**given[ident]) for ident in drawn}


def _refuse_other_answers(scores: ScoreFile, answers: AnswerFile) -> None:
    if (scores.setup, scores.asked) != (answers.setup, answers.asked):
        raise ValueError("the scores and the answers are of another setup or set of questions")
    scored = {s.id: s.made_from.get("answer") for s in scores.scores}
    saved = {a.id: answer_hash(a) for a in answers.answers}
    if other := sorted(i for i in scored.keys() | saved.keys() if scored.get(i) != saved.get(i)):
        raise ValueError(f"the scores were given to other answers than these: {', '.join(other)}")


def _collapsed(answer: str) -> str:
    """The answer as a sheet holds it, whatever a spreadsheet program did to its line breaks."""
    return " ".join(printable(answer).split())


def _whole(cell: object) -> int | None:
    """A cell as a score, or None. Excel may keep a number as 4, 4.0 or the text "4"."""
    if isinstance(cell, bool):
        return None
    try:
        value = float(str(cell).strip())
    except ValueError:
        return None
    return int(value) if value in range(1, 6) else None


# --- What is kept of it


class AuthorScore(BaseModel):
    id: str  # of the question
    author: Scores
    judge: Scores


class AuthorFile(BaseModel):
    """The author's scores beside the judge's, without any text, so that it can be published."""

    setup: str
    asked: str
    judge: str
    scores: list[AuthorScore]


def load_author(path: Path) -> AuthorFile:
    return AuthorFile.model_validate_json(Path(path).read_bytes())


def save_author(path: Path, scores: ScoreFile, author: Mapping[str, Scores]) -> None:
    """Keep the author's scores of a sheet. Those of other sheets for the same answers stay."""
    judged = {s.id: s.score for s in scores.scores}
    given = {s.id: s.author for s in load_author(path).scores} if Path(path).exists() else {}
    given.update(author)
    kept = [
        # Without the judge's reasons, which a score of its own also holds.
        AuthorScore(id=ident, author=given[ident], judge=Scores(**dict(judged[ident])))
        for ident in sorted(given)
    ]
    file = AuthorFile(setup=scores.setup, asked=scores.asked, judge=scores.judge, scores=kept)
    save_json(Path(path), file.model_dump(mode="json"))
