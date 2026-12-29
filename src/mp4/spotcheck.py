"""A sheet on which the author judges some pairs blind, and how often the model agreed.

Only pairs that the model judged are drawn, because a quote settles the others. Workbooks need
openpyxl, which comes with the `pdf` extra.
"""

import random
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from .questions import BroadQuestion
from .relevance import Judgement, QuestionLabels
from .schemas import Chunk

PAIRS = 30
SEED = 41
ANSWER = "Relevant? (yes or no)"
_NUMBER, _QUESTION, _POINTS, _PASSAGE = "No.", "Question", "Key points", "Passage"
_QUESTION_ID, _PASSAGE_ID = "Question ID", "Passage ID"
_WIDTHS = {_NUMBER: 6, _QUESTION: 35, _POINTS: 50, _PASSAGE: 80, ANSWER: 14,
           _QUESTION_ID: 12, _PASSAGE_ID: 38}  # fmt: skip
_RULE = "Relevant means that the passage by itself fully states at least one of the key points."

Pair = tuple[str, str]  # question id, chunk id


# --- Workbooks to fill in


def refuse_existing(path: Path) -> None:
    if Path(path).exists():
        raise FileExistsError(f"{path} exists already and may hold answers: choose another name")


def numbered(texts: Iterable[str]) -> str:
    return "\n".join(f"{n}. {text}" for n, text in enumerate(texts, 1))


def printable(text: str) -> str:
    """The text without the characters that a workbook cannot hold."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    return ILLEGAL_CHARACTERS_RE.sub("", text)


def save_workbook(
    path: Path,
    title: str,
    rows: Sequence[Mapping[str, str | int | None]],
    widths: Mapping[str, int],
    to_fill: Mapping[str, str],
    choices: Sequence[str],
) -> None:
    """One row for each of `rows`, with the columns of `widths`.

    `to_fill` names the columns to answer in and the rule for each, and `choices` what they take.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    path = Path(path)
    refuse_existing(path)
    book = Workbook()
    sheet = book.active
    sheet.title = title
    sheet.append(list(widths))
    for at, row in enumerate(rows, 2):
        for column, name in enumerate(widths, 1):
            cell, value = sheet.cell(at, column), row[name]
            if isinstance(value, str):
                cell.value = printable(value)
                cell.data_type = "s"  # text that starts with "=" is not a formula
            else:
                cell.value = value
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column, width in zip(sheet.columns, widths.values(), strict=True):
        column[0].font = Font(bold=True)
        sheet.column_dimensions[column[0].column_letter].width = width
    sheet.freeze_panes = "A2"
    for name, rule in to_fill.items():
        allowed = DataValidation(type="list", formula1=f'"{",".join(choices)}"', allow_blank=True)
        allowed.promptTitle, allowed.prompt, allowed.showInputMessage = name[:32], rule, True
        at = sheet.cell(1, list(widths).index(name) + 1).column_letter
        allowed.add(f"{at}2:{at}{len(rows) + 1}")
        sheet.add_data_validation(allowed)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def read_workbook(path: Path, columns: Iterable[str]) -> list[dict]:
    """The rows that hold anything. A column that is not there is an error."""
    from openpyxl import load_workbook

    header, *rows = load_workbook(path, data_only=True).active.iter_rows(values_only=True)
    if absent := [name for name in columns if name not in header]:
        raise ValueError(f"{path} has no column named {', '.join(absent)}")
    return [dict(zip(header, row, strict=True)) for row in rows if any(v is not None for v in row)]


# --- Pairs of a question and a passage


class SheetScore(NamedTuple):
    agreed: int
    pairs: int

    @property
    def agreement(self) -> float:
        return self.agreed / self.pairs


def _pairs(judged: Iterable[tuple[str, Sequence[Judgement]]]) -> tuple[dict[Pair, bool], int]:
    """What the model judged, and how many pairs it judged both ways, from each question's id and
    its judgements.

    Chunkers can cut the same passage, and the book can repeat one. To the reader that is one
    pair, so passages are told apart by their text. A pair with both verdicts has none to compare.
    """
    ids: dict[Pair, str] = {}  # (question id, hash of the text) -> the chunk id to show
    verdicts: dict[Pair, set[bool]] = {}
    for question_id, judgements in judged:
        for j in judgements:
            if j.source == "model":
                key = (question_id, j.text)
                ids[key] = min(ids.get(key, str(j.chunk_id)), str(j.chunk_id))
                verdicts.setdefault(key, set()).add(j.relevant)
    clear = {(k[0], ids[k]): given == {True} for k, given in verdicts.items() if len(given) == 1}
    return clear, len(verdicts) - len(clear)


def conflicts(judged: dict[str, list[QuestionLabels]]) -> int:
    """How many pairs of question and passage text the model judged both ways."""
    return _pairs((q.id, q.judgements) for labels in judged.values() for q in labels)[1]


def _first_pairs(judged: dict[str, list[QuestionLabels]]) -> tuple[dict[Pair, bool], int]:
    """Those of the first labels only: a sheet that the author filled still has to fit the draw
    when the labels were extended since."""
    return _pairs((q.id, q.first) for labels in judged.values() for q in labels)


def _draw(judged: dict[str, list[QuestionLabels]], n: int, seed: int) -> dict[Pair, bool]:
    """The pairs of the sheet in its order, each with the model's verdict.

    Drawn again to score a sheet, so that the sheet need not say anything about the verdicts.
    """
    if n < 2 or n % 2:
        raise ValueError(f"the number of pairs must be even, to balance them, not {n}")
    if any(q.half != "tune" for labels in judged.values() for q in labels):
        raise ValueError("a sheet is only made from the tuning half")
    verdicts, both_ways = _first_pairs(judged)
    chosen: list[Pair] = []
    draw = random.Random(f"{seed}/draw")
    for verdict, name in ((True, "relevant"), (False, "not relevant")):
        pairs = sorted(p for p, relevant in verdicts.items() if relevant is verdict)
        if len(pairs) < n // 2:
            raise ValueError(
                f"only {len(pairs)} pairs were judged {name}, and {n // 2} are needed "
                f"({both_ways} others got both verdicts)"
            )
        chosen += draw.sample(pairs, n // 2)
    # Sorted before it is shuffled: the order then depends on which pairs these are, and not on
    # which verdict each one has.
    chosen.sort()
    random.Random(f"{seed}/order").shuffle(chosen)
    return {pair: verdicts[pair] for pair in chosen}


def write_sheet(
    path: Path,
    questions: Sequence[BroadQuestion],
    judged: dict[str, list[QuestionLabels]],
    chunks: Sequence[Chunk],
    n: int = PAIRS,
    seed: int = SEED,
) -> int:
    """Write `n` pairs to judge, half of them relevant to the model, without saying which.

    Returns how many pairs were left out of the draw because they got both verdicts.
    `judged` holds the tuning labels by chunker, and `chunks` the chunks of all those chunkers.
    """
    refuse_existing(path)
    pairs = _draw(judged, n, seed)
    asked = {q.id: q for q in questions}
    texts = {str(c.id): c.content for c in chunks}

    rows = []
    for number, (question_id, chunk_id) in enumerate(pairs, 1):
        question = asked[question_id]
        rows.append(
            {
                _NUMBER: number,
                _QUESTION: question.question,
                _POINTS: numbered(p.text for p in question.key_points),
                _PASSAGE: texts[chunk_id],
                ANSWER: None,
                _QUESTION_ID: question_id,
                _PASSAGE_ID: chunk_id,
            }
        )
    save_workbook(path, "Pairs", rows, _WIDTHS, {ANSWER: _RULE}, ("yes", "no"))
    return _first_pairs(judged)[1]


def score_sheet(
    path: Path, judged: dict[str, list[QuestionLabels]], n: int = PAIRS, seed: int = SEED
) -> SheetScore:
    """How many of the author's answers match the model's verdicts.

    Give the labels, `n` and `seed` that the sheet was written with. An answer that is not yes or
    no is an error, as is a row that is missing or was not drawn.
    """
    rows = read_workbook(path, _WIDTHS)
    verdicts = _draw(judged, n, seed)
    if sorted((str(r[_QUESTION_ID]), str(r[_PASSAGE_ID])) for r in rows) != sorted(verdicts):
        raise ValueError(f"{path} does not hold exactly the {n} pairs drawn from these labels")
    answers = {(r[_QUESTION_ID], r[_PASSAGE_ID]): str(r[ANSWER]).strip().lower() for r in rows}
    if unclear := [str(r[_NUMBER]) for r in rows
                   if answers[r[_QUESTION_ID], r[_PASSAGE_ID]] not in ("yes", "no")]:  # fmt: skip
        raise ValueError(f"{path} needs yes or no in row No. {', '.join(unclear)}")
    agreed = sum((answers[pair] == "yes") == relevant for pair, relevant in verdicts.items())
    return SheetScore(agreed, len(rows))
