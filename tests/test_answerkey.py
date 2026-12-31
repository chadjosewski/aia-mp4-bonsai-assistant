import json

import pytest
from pydantic import ValidationError
from test_questions import BOOK, question, section

from mp4.answerkey import AnswerKey, Core, apply_keys, load_keys, mark_core, problems, save
from mp4.files import save_json
from mp4.questions import FILES, RECORD, KeyPoint, load_questions

SEEDS = {"q001": BOOK[0].id, "q002": BOOK[1].id}


@pytest.fixture
def folder(tmp_path):
    out = tmp_path / "v5"
    held = question(id="q002", question="Which label comes before the others?", half="held_out")
    save_json(out / FILES["tune"], [question().model_dump()])
    save_json(out / FILES["held_out"], [held.model_dump()])
    save_json(out / RECORD, {"settings": {"n": 2}, "seeds": SEEDS, "rejected": []})
    return out


def key(ident="q001", sections=BOOK[:3], ends=".", **changes) -> AnswerKey:
    points = [
        KeyPoint(
            text=f"Item {n} needs a label{ends}",
            section_id=s.id,
            quote=" ".join(s.text.split()[:6]),
        )
        for n, s in enumerate(sections)
    ]
    fields = {"id": ident, "question": f"What does part {ident} need?", "key_points": points}
    return AnswerKey(**{**fields, **changes})


def test_the_answer_is_the_key_points_joined_and_the_half_stays(folder):
    made, wrong = apply_keys([key("q002"), key()], folder, BOOK)
    assert wrong == {}
    assert [(q.id, q.half) for q in made] == [("q001", "tune"), ("q002", "held_out")]
    assert made[0].answer == "Item 0 needs a label. Item 1 needs a label. Item 2 needs a label."


def test_a_key_that_fails_a_check_is_named_with_its_reason_only(folder):
    bad = key()
    bad.key_points[1].quote = "Words that the section does not hold"
    made, wrong = apply_keys([bad, key("q002", BOOK[2:5]), key("q009")], folder, BOOK)
    assert made == []
    assert wrong == {
        "q001": "quote_not_in_section",
        "q002": "seed_not_used",
        "q009": "no such question",
    }


def test_a_point_that_would_run_into_the_next_is_refused(folder):
    assert apply_keys([key(ends="")], folder, BOOK)[1] == {"q001": "point_is_no_sentence"}


def test_a_section_that_is_not_approved_cannot_be_quoted(folder):
    other = section(20)
    keys = [key(sections=[*BOOK[:2], other])]
    assert apply_keys(keys, folder, BOOK)[1] == {"q001": "unknown_section"}


def test_saving_keeps_the_record_and_says_which_questions_changed(folder, tmp_path):
    same = question().question
    made, _ = apply_keys([key(question=same), key("q002")], folder, BOOK)
    out = tmp_path / "v6"
    save(made, folder, out)
    record = json.loads((out / RECORD).read_text(encoding="utf-8"))
    assert record["seeds"] == SEEDS
    assert record["answer_keys"]["questions_changed"] == ["q002"]
    assert record["answer_keys"]["rules"].startswith("answer_key_rules_v2.md ")
    assert [q.id for q in load_questions(out)] == ["q001"]
    assert [q.id for q in load_questions(out, "held_out")] == ["q002"]
    with pytest.raises(ValueError, match="not empty"):
        save(made, folder, out)


def test_an_incomplete_set_is_not_saved(folder, tmp_path):
    made, _ = apply_keys([key()], folder, BOOK)
    with pytest.raises(ValueError, match="q002"):
        save(made, folder, tmp_path / "v6")
    assert not (tmp_path / "v6").exists()


def test_two_keys_for_one_question_are_refused(tmp_path):
    for name in ("a.json", "b.json"):
        save_json(tmp_path / name, [key().model_dump()])
    with pytest.raises(ValueError, match="q001"):
        load_keys([tmp_path / "a.json", tmp_path / "b.json"])


@pytest.fixture
def long(folder):
    """Questions with six key points each."""
    keys = [key(i, BOOK[:6] if i == "q001" else BOOK[1:7]) for i in ("q001", "q002")]
    made, wrong = apply_keys(keys, folder, BOOK)
    assert wrong == {}
    save(made, folder, folder.parent / "v6")
    return folder.parent / "v6"


def test_core_points_are_marked_and_nothing_else_changes(long, tmp_path):
    picks = [Core(id="q002", core=[1, 2, 3, 4, 5]), Core(id="q001", core=[1, 3, 4, 5, 6])]
    mark_core(long, picks, tmp_path / "v7")
    (q,), (before,) = load_questions(tmp_path / "v7"), load_questions(long)
    assert [p.core for p in q.key_points] == [True, False, True, True, True, True]
    assert (q.answer, [p.text for p in q.key_points]) == (
        before.answer,
        [p.text for p in before.key_points],
    )
    record = json.loads((tmp_path / "v7" / RECORD).read_text(encoding="utf-8"))
    assert record["core_points"] == {"each": 5, "from": "v6"} and record["seeds"] == SEEDS


@pytest.mark.parametrize("numbers", [[1, 2, 3, 4, 7], [1, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
def test_picks_that_are_not_five_points_are_refused(long, tmp_path, numbers):
    picks = [Core(id="q001", core=numbers), Core(id="q002", core=[1, 2, 3, 4, 5])]
    with pytest.raises(ValueError, match="q001"):
        mark_core(long, picks, tmp_path / "v7")
    assert not (tmp_path / "v7").exists()


def test_every_question_needs_a_pick(long, tmp_path):
    with pytest.raises(ValueError, match="one for each"):
        mark_core(long, [Core(id="q001", core=[1, 2, 3, 4, 5])], tmp_path / "v7")


def test_a_file_that_cannot_be_read_shows_none_of_its_words(tmp_path):
    bad = [{"id": "q001", "question": "SECRET?", "key_points": [{"text": "SECRET point"}]}]
    save_json(tmp_path / "bad.json", bad)
    with pytest.raises(ValidationError) as caught:
        load_keys([tmp_path / "bad.json"])
    assert "SECRET" not in problems(caught.value)
    assert "0.key_points.0.quote: missing" in problems(caught.value)
