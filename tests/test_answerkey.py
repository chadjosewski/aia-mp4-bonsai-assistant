import json

import pytest
from test_questions import BOOK, question, section

from mp4.answerkey import AnswerKey, apply_keys, load_keys, save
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
    assert record["answer_keys"]["rules"].startswith("answer_key_rules_v1.md ")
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
