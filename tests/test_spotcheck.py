import pytest

from mp4.questions import BroadQuestion, KeyPoint
from mp4.relevance import Judgement, QuestionLabels, text_hash
from mp4.schemas import Chunk, stable_id
from mp4.spotcheck import ANSWER, SheetScore, conflicts, score_sheet, write_sheet

openpyxl = pytest.importorskip("openpyxl")

QUESTIONS = [
    BroadQuestion(
        id=f"q00{q}",
        question=f"What about {q}?",
        answer="This.",
        key_points=[KeyPoint(text=f"=Point {q}.{n}", section_id="s", quote="a b") for n in (1, 2)],
        half="tune",
    )
    for q in range(5)
]
CHUNKS = [
    Chunk(id=stable_id(i), content=f"=Passage {i} \x0b text.", metadata={"source": "a.pdf"})
    for i in range(12)
]

CHUNKS_AND_COPIES = [
    *CHUNKS,
    *(c.model_copy(update={"id": stable_id("other", c.id)}) for c in CHUNKS),
]


def judgement(chunk: Chunk, relevant: bool, source: str) -> Judgement:
    return Judgement(
        chunk_id=chunk.id, text=text_hash(chunk.content), relevant=relevant, source=source
    )


def judged(relevant=lambda i: i % 2 == 0, half="tune", source="model") -> list[QuestionLabels]:
    """Six pairs a question for each of the two verdicts, and one that a quote settled."""
    return [
        QuestionLabels(
            id=q.id,
            half=half,
            made_from={},
            judgements=[
                *(judgement(c, relevant(i), source) for i, c in enumerate(CHUNKS[1:], 1)),
                judgement(CHUNKS[0], True, "quote"),
            ],
        )
        for q in QUESTIONS
    ]


LABELS = {"fixed": judged(), "semantic": judged()}


def cells(path) -> list[list]:
    return [[c.value for c in row] for row in openpyxl.load_workbook(path).active.iter_rows()]


def fill(path, answer) -> None:
    """Answer each row with `answer(row number, passage text)`."""
    book = openpyxl.load_workbook(path)
    rows = list(book.active.iter_rows(min_row=2))
    header = [c.value for c in book.active[1]]
    for n, row in enumerate(rows, 1):
        row[header.index(ANSWER)].value = answer(n, row[header.index("Passage")].value)
    book.save(path)


def verdict(n, passage) -> str:
    return "yes" if int(passage.split()[1]) % 2 == 0 else "no"


def flipped(n, passage) -> str:
    said = verdict(n, passage)
    return said if n > 6 else {"yes": "no", "no": "yes"}[said]


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "sheet.xlsx"
    write_sheet(path, QUESTIONS, LABELS, CHUNKS)
    return path


def test_the_sheet_holds_thirty_balanced_pairs_judged_by_the_model(sheet):
    header, *rows = cells(sheet)
    passages = [r[header.index("Passage")] for r in rows]
    assert len(rows) == 30
    said = [verdict(0, p) for p in passages]
    assert said.count("yes") == said.count("no") == 15
    assert said != sorted(said) and said != sorted(said, reverse=True)
    assert not any(p.startswith("=Passage 0 ") for p in passages)
    pairs = {(r[header.index("Question ID")], r[header.index("Passage ID")]) for r in rows}
    assert len(pairs) == 30  # none twice, though two chunkers share these chunks
    assert all(r[header.index(ANSWER)] is None for r in rows)
    assert all("Point" in r[header.index("Key points")] for r in rows)


def test_text_like_a_formula_stays_text(sheet):
    assert {c.data_type for row in openpyxl.load_workbook(sheet).active.iter_rows(min_row=2)
            for c in row if isinstance(c.value, str)} == {"s"}  # fmt: skip


def test_the_sheet_is_the_same_when_every_verdict_is_the_opposite(tmp_path):
    """So nothing in it, the order and the layout included, can depend on a verdict."""
    contents = []
    for turned in (0, 1):
        labels = {"fixed": judged(lambda i, t=turned: i % 2 == t)[:3]}
        for asked in labels["fixed"]:  # just as many of each as are drawn
            asked.judgements = asked.judgements[:10]
        path = tmp_path / f"{turned}.xlsx"
        write_sheet(path, QUESTIONS, labels, CHUNKS)
        book = openpyxl.load_workbook(path)
        looks = [
            (c.coordinate, c.value, c.fill.fgColor.rgb, c.font.b, c.comment)
            for row in book.active.iter_rows()
            for c in row
        ]
        contents.append((book.sheetnames, looks))
    assert contents[0] == contents[1]


def test_an_existing_sheet_is_never_overwritten(sheet):
    with pytest.raises(FileExistsError, match="sheet.xlsx"):
        write_sheet(sheet, QUESTIONS, LABELS, CHUNKS)


def test_too_few_pairs_of_a_verdict_are_refused(tmp_path):
    with pytest.raises(ValueError, match="relevant"):
        write_sheet(tmp_path / "s.xlsx", QUESTIONS, {"fixed": judged(lambda i: False)}, CHUNKS)
    with pytest.raises(ValueError, match="even"):
        write_sheet(tmp_path / "s.xlsx", QUESTIONS, LABELS, CHUNKS, n=29)


def test_held_out_labels_never_reach_a_sheet(tmp_path):
    with pytest.raises(ValueError, match="tuning"):
        write_sheet(tmp_path / "s.xlsx", QUESTIONS, {"fixed": judged(half="held_out")}, CHUNKS)
    assert not list(tmp_path.iterdir())


def test_agreement_is_the_share_of_pairs_with_the_same_verdict(sheet):
    fill(sheet, lambda n, p: f" {verdict(n, p).upper()} ")
    assert score_sheet(sheet, LABELS) == SheetScore(agreed=30, pairs=30)
    fill(sheet, flipped)
    score = score_sheet(sheet, LABELS)
    assert score == SheetScore(agreed=24, pairs=30) and score.agreement == 0.8


@pytest.mark.parametrize("wrong", [None, "", "  ", "maybe", "0", 1])
def test_an_empty_or_unknown_answer_is_an_error_that_names_its_row(sheet, wrong):
    fill(sheet, lambda n, p: wrong if n in (3, 7) else verdict(n, p))
    with pytest.raises(ValueError, match="3, 7"):
        score_sheet(sheet, LABELS)


def test_a_sheet_that_lost_a_row_or_belongs_to_other_labels_is_refused(sheet):
    fill(sheet, verdict)
    with pytest.raises(ValueError, match="pairs"):
        score_sheet(sheet, {"fixed": judged()[1:]})
    book = openpyxl.load_workbook(sheet)
    book.active.delete_rows(5)
    book.save(sheet)
    with pytest.raises(ValueError, match="pairs"):
        score_sheet(sheet, LABELS)


def test_rows_may_be_sorted_by_the_author(sheet):
    fill(sheet, verdict)
    book = openpyxl.load_workbook(sheet)
    rows = [[c.value for c in r] for r in book.active.iter_rows(min_row=2)]
    for at, row in enumerate(reversed(rows), 2):
        for column, value in enumerate(row, 1):
            book.active.cell(at, column).value = value
            book.active.cell(at, column).data_type = "s" if isinstance(value, str) else "n"
    book.save(sheet)
    assert score_sheet(sheet, LABELS).agreement == 1


def with_other_ids(labels: list[QuestionLabels]) -> list[QuestionLabels]:
    """The same passages, as another chunker names them when it finds them elsewhere."""
    copied = [q.model_copy(deep=True) for q in labels]
    for q in copied:
        for j in q.judgements:
            j.chunk_id = stable_id("other", j.chunk_id)
    return copied


@pytest.mark.parametrize("other_ids", [False, True])
def test_pairs_that_two_chunkers_judged_differently_are_counted_and_left_off(tmp_path, other_ids):
    # They agree on the first 8 passages and not on the last 3, for each of the 5 questions.
    turned = judged(lambda i: (i % 2 == 0) == (i <= 8))
    labels = {"fixed": judged(), "semantic": with_other_ids(turned) if other_ids else turned}
    assert conflicts(labels) == 15 and conflicts(LABELS) == 0
    path = tmp_path / "s.xlsx"
    assert write_sheet(path, QUESTIONS, labels, CHUNKS_AND_COPIES) == 15
    header, *rows = cells(path)
    numbers = {int(r[header.index("Passage")].split()[1]) for r in rows}
    assert len(rows) == 30 and numbers <= set(range(1, 9))
    pairs = {(r[header.index("Question ID")], r[header.index("Passage")]) for r in rows}
    assert len(pairs) == 30  # no text twice for one question
    fill(path, verdict)
    assert score_sheet(path, labels).agreement == 1


def test_nothing_is_left_when_every_pair_is_in_conflict(tmp_path):
    labels = {"fixed": judged(), "semantic": judged(lambda i: i % 2 == 1)}
    with pytest.raises(ValueError, match="judged relevant.*55 .*both verdicts"):
        write_sheet(tmp_path / "s.xlsx", QUESTIONS, labels, CHUNKS)
