"""A sheet on which the author judges some pairs blind, and how often the model agreed.

Only pairs that the model judged are drawn, because a quote settles the others. Workbooks need
openpyxl, which comes with the `pdf` extra.
"""

import random
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from .questions import BroadQuestion
from .relevance import QuestionLabels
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


class SheetScore(NamedTuple):
    agreed: int
    pairs: int

    @property
    def agreement(self) -> float:
        return self.agreed / self.pairs


def _draw(judged: dict[str, list[QuestionLabels]], n: int, seed: int) -> dict[Pair, bool]:
    """The pairs of the sheet in its order, each with the model's verdict.

    Drawn again to score a sheet, so that the sheet need not say anything about the verdicts.
    """
    if n < 2 or n % 2:
        raise ValueError(f"the number of pairs must be even, to balance them, not {n}")
    if any(q.half != "tune" for labels in judged.values() for q in labels):
        raise ValueError("a sheet is only made from the tuning half")
    verdicts: dict[Pair, bool] = {}
    for chunker in sorted(judged):
        for labels in judged[chunker]:
            for j in labels.judgements:
                if j.source == "model":
                    # Two chunkers can cut the same chunk; it is one pair to the reader.
                    verdicts.setdefault((labels.id, str(j.chunk_id)), j.relevant)
    chosen: list[Pair] = []
    draw = random.Random(f"{seed}/draw")
    for verdict, name in ((True, "relevant"), (False, "not relevant")):
        pairs = sorted(p for p, relevant in verdicts.items() if relevant is verdict)
        if len(pairs) < n // 2:
            raise ValueError(f"only {len(pairs)} pairs were judged {name}, and {n // 2} are needed")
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
) -> None:
    """Write `n` pairs to judge, half of them relevant to the model, without saying which.

    `judged` holds the tuning labels by chunker, and `chunks` the chunks of all those chunkers.
    """
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists already and may hold answers: choose another name")
    pairs = _draw(judged, n, seed)
    asked = {q.id: q for q in questions}
    texts = {str(c.id): c.content for c in chunks}

    book = Workbook()
    sheet = book.active
    sheet.title = "Pairs"
    sheet.append(list(_WIDTHS))
    for number, (question_id, chunk_id) in enumerate(pairs, 1):
        question = asked[question_id]
        row = {
            _NUMBER: number,
            _QUESTION: question.question,
            _POINTS: "\n".join(f"{i}. {p.text}" for i, p in enumerate(question.key_points, 1)),
            _PASSAGE: texts[chunk_id],
            ANSWER: None,
            _QUESTION_ID: question_id,
            _PASSAGE_ID: chunk_id,
        }
        for column, value in enumerate(row.values(), 1):
            cell = sheet.cell(number + 1, column)
            if isinstance(value, str):
                cell.value = ILLEGAL_CHARACTERS_RE.sub("", value)
                cell.data_type = "s"  # text that starts with "=" is not a formula
            else:
                cell.value = value
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for column, width in zip(sheet.columns, _WIDTHS.values(), strict=True):
        column[0].font = Font(bold=True)
        sheet.column_dimensions[column[0].column_letter].width = width
    sheet.freeze_panes = "A2"
    choices = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    choices.promptTitle, choices.prompt, choices.showInputMessage = "Relevant?", _RULE, True
    at = sheet.cell(1, list(_WIDTHS).index(ANSWER) + 1).column_letter
    choices.add(f"{at}2:{at}{len(pairs) + 1}")
    sheet.add_data_validation(choices)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def score_sheet(
    path: Path, judged: dict[str, list[QuestionLabels]], n: int = PAIRS, seed: int = SEED
) -> SheetScore:
    """How many of the author's answers match the model's verdicts.

    Give the labels, `n` and `seed` that the sheet was written with. An answer that is not yes or
    no is an error, as is a row that is missing or was not drawn.
    """
    from openpyxl import load_workbook

    header, *rows = load_workbook(path, data_only=True).active.iter_rows(values_only=True)
    if absent := [name for name in _WIDTHS if name not in header]:
        raise ValueError(f"{path} has no column named {', '.join(absent)}")
    rows = [dict(zip(header, row, strict=True)) for row in rows if any(v is not None for v in row)]
    verdicts = _draw(judged, n, seed)
    if sorted((str(r[_QUESTION_ID]), str(r[_PASSAGE_ID])) for r in rows) != sorted(verdicts):
        raise ValueError(f"{path} does not hold exactly the {n} pairs drawn from these labels")
    answers = {(r[_QUESTION_ID], r[_PASSAGE_ID]): str(r[ANSWER]).strip().lower() for r in rows}
    if unclear := [str(r[_NUMBER]) for r in rows
                   if answers[r[_QUESTION_ID], r[_PASSAGE_ID]] not in ("yes", "no")]:  # fmt: skip
        raise ValueError(f"{path} needs yes or no in row No. {', '.join(unclear)}")
    agreed = sum((answers[pair] == "yes") == relevant for pair, relevant in verdicts.items())
    return SheetScore(agreed, len(rows))
