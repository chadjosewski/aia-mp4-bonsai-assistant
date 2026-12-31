import json
import os
import re
from pathlib import Path

import pytest
from test_experiment import GRID, Folders, grid_file, script

from mp4 import heldout as held_out_module
from mp4.answers import (
    AnswerFile,
    AnswersMismatch,
    Asked,
    answer_all,
    by_id,
    estimate,
    load_answers,
    load_uncovered,
    restore,
)
from mp4.config import load_settings
from mp4.embedding import HashEmbedder
from mp4.experiment import experiment_id, load_grid
from mp4.heldout import heldout
from mp4.llm import BadReply, CapReached, FakeLLM, LLMError, Refused
from mp4.schemas import Chunk, RetrievalResult, stable_id

SETTINGS = load_settings(GRID.parents[1] / "baseline.yaml")
CHUNKS = [
    Chunk(
        id=stable_id("p", n),
        content=f"Invented passage {n} about gutters.",
        metadata={"source": "a.pdf", "page_number": n},
    )
    for n in range(1, 6)
]
ASKED = [Asked(f"q{n}", f"What about {n}?") for n in range(3)]
GOOD = {"answer": "Gutters slope [2], and drain [4].", "covered": True}
DECLINE = {"answer": "Nothing on that.", "covered": False}


class Search:
    settings = SETTINGS

    def retrieve(self, query, top_k=None):
        return [RetrievalResult(chunk=c, score=0.5, retriever_type="dense") for c in CHUNKS]


def head(**changes) -> AnswerFile:
    made = {"setup": "s", "config": SETTINGS, "asked": "tune", "made_from": {"model": "m"},
            "expected": 3, "answers": []}  # fmt: skip
    return AnswerFile(**{**made, **changes})


def run(path, *replies, asked=ASKED, head=head()):  # noqa: B008
    llm = FakeLLM(list(replies))
    return answer_all(asked, Search(), llm, path=path, head=head), llm


def test_a_saved_answer_names_its_passages_and_holds_none_of_their_text(tmp_path):
    path = tmp_path / "a.json"
    made, _ = run(path, GOOD, DECLINE, GOOD)
    text = path.read_text(encoding="utf-8")
    assert "Invented passage" not in text and "What about" not in text
    assert load_answers(path).answers == made
    assert [(c.number, c.page_number) for c in made[0].citations] == [(2, 2), (4, 4)]
    assert [p.chunk_id for p in made[0].passages] == [c.id for c in CHUNKS]
    assert [a.declined for a in made] == [False, True, False]


def test_a_failed_answer_is_kept_as_failed_and_not_asked_for_again(tmp_path):
    path = tmp_path / "a.json"
    bad = {"answer": "It is so [9].", "covered": True}
    made, _ = run(path, GOOD, bad, bad, GOOD)
    assert "could not be trusted" in made[1].error and not made[1].declined
    again, llm = run(path)
    assert again == made and llm.calls == []


def test_an_unreadable_reply_fails_one_answer_and_a_failing_service_stops_the_run(tmp_path):
    path = tmp_path / "a.json"
    for stop in (LLMError("could not reach the server"), CapReached("cap")):
        with pytest.raises(type(stop)):
            run(path, BadReply("odd"), stop)
        path_answers = load_answers(path).answers
        assert [a.id for a in path_answers] == ["q0"] and path_answers[0].error
        path.unlink()
    with pytest.raises(LLMError):
        run(path, GOOD, LLMError("down"))
    made, llm = run(path, GOOD, GOOD)
    assert len(llm.calls) == 2 and len(made) == 3


def test_a_saved_failure_names_its_kind_and_no_text_of_the_server_or_the_model(tmp_path):
    path = tmp_path / "a.json"
    refusal = Refused("Invented passage 1 about gutters.", "refused (400)")
    bad = {"answer": "So [3 Invented passage 1 about gutters].", "covered": True}
    made, _ = run(path, refusal, BadReply("Invented passage 2"), bad, bad)
    assert made[0].error == "refused (400)" and all(a.error for a in made)
    assert "Invented passage" not in path.read_text(encoding="utf-8")


def test_a_refused_question_is_a_failed_answer_and_the_run_goes_on(tmp_path):
    path = tmp_path / "a.json"
    made, _ = run(path, Refused("no"), GOOD, Refused("no"))
    assert [bool(a.error) for a in made] == [True, False, True]
    again, llm = run(path)
    assert again == made and llm.calls == []


def test_three_refused_questions_next_to_each_other_stop_the_run_and_are_asked_again(tmp_path):
    path = tmp_path / "a.json"
    asked = [Asked(f"q{n}", f"What about {n}?") for n in range(5)]
    with pytest.raises(LLMError, match="3 questions in a row.*q1.*q2.*q3"):
        run(path, GOOD, *[Refused("no")] * 3, asked=asked)
    assert [a.id for a in load_answers(path).answers] == ["q0"]
    made, llm = run(path, *[GOOD] * 4, asked=asked)
    assert len(llm.calls) == 4 and not any(a.error for a in made)


def test_one_question_refused_three_times_is_not_three_questions(tmp_path):
    asked = [Asked(ident, f"What of {ident}?", n) for ident in "ab" for n in (1, 2, 3)]
    made, _ = run(tmp_path / "a.json", *[Refused("no")] * 6, asked=asked)
    assert len(made) == 6 and all(a.error for a in made)


def test_a_run_is_not_continued_with_anything_else(tmp_path):
    path = tmp_path / "a.json"
    run(path, GOOD, GOOD, GOOD)
    with pytest.raises(AnswersMismatch, match="another model"):
        run(path, head=head(made_from={"model": "other"}))
    with pytest.raises(AnswersMismatch, match="setup"):
        run(path, head=head(setup="t"))
    with pytest.raises(AnswersMismatch, match="q0"):
        run(path, asked=[Asked("q0", "Reworded?"), *ASKED[1:]])


def test_an_answer_is_put_together_again_only_from_the_same_passages(tmp_path):
    made, _ = run(tmp_path / "a.json", GOOD, GOOD, GOOD)
    back = restore(made[0], "What about 0?", by_id(CHUNKS))
    assert back.chunks_used == CHUNKS and back.citations[0].text_snippet == CHUNKS[1].content
    with pytest.raises(AnswersMismatch, match="wording"):
        restore(made[0], "What else?", by_id(CHUNKS))
    changed = CHUNKS[4].model_copy(update={"content": "Other text."})
    for chunks in (CHUNKS[:4], [*CHUNKS[:4], changed]):
        with pytest.raises(AnswersMismatch, match="passage"):
            restore(made[0], "What about 0?", by_id(chunks))


def test_the_estimate_counts_the_passages_and_the_question():
    need = estimate(ASKED, Search())
    assert need.calls == 3
    assert need.tokens > 3 * sum(len(c.content) for c in CHUNKS) // 4


@pytest.mark.parametrize(
    "questions",
    [[], [{"id": "a", "question": " "}], [{"id": "a", "question": "x"}] * 2],
)
def test_a_poor_list_of_uncovered_questions_is_refused(tmp_path, questions):
    path = tmp_path / "n.json"
    path.write_text(json.dumps(questions), encoding="utf-8")
    with pytest.raises(ValueError, match="id of its own"):
        load_uncovered(path)


# --- The script

NAME = "fixed-bm25"


@pytest.fixture
def folders(tmp_path, monkeypatch):
    made = Folders(tmp_path)
    made.label(monkeypatch)
    return made


@pytest.fixture
def answering(tmp_path, monkeypatch):
    module = script("answer_questions")
    monkeypatch.setattr(module, "GUARD", tmp_path / "runs.json")
    monkeypatch.setattr(module, "USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.setattr(module, "CACHE", tmp_path / "cache")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return module


def argv(folders, *more, setup=NAME) -> list[str]:
    return [str(GRID), setup, "-p", str(folders.papers), "-q", str(folders.questions),
            "-l", str(folders.labels), "-o", str(folders.root / "answers"), *more]  # fmt: skip


def test_the_script_answers_the_tuning_half_and_never_opens_the_other(folders, answering, capsys):
    (folders.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    assert answering.main(argv(folders, "--fake")) == 0
    printed = capsys.readouterr().out
    assert "3 asked" in printed and "mean nothing" in printed
    assert re.search(r"3 calls, about [\d,]+ input tokens", printed)
    saved = load_answers(folders.root / "answers" / f"{NAME}.tune.json")
    assert [a.id for a in saved.answers] == ["tune-0", "tune-1", "tune-2"]


def test_uncovered_questions_are_asked_three_times_in_a_file_of_their_own(folders, answering):
    path = folders.root / "none.json"
    path.write_text(json.dumps([{"id": "n1", "question": "How do I bake bread?"}]))
    assert answering.main(argv(folders, "--fake", "--not-covered", str(path))) == 0
    saved = load_answers(folders.root / "answers" / f"{NAME}.not_covered.json")
    assert [(a.id, a.repeat) for a in saved.answers] == [("n1", 1), ("n1", 2), ("n1", 3)]
    assert saved.expected == 3


def test_a_paid_run_needs_the_key_and_a_name_that_is_in_the_grid(folders, answering, capsys):
    assert answering.main(argv(folders, "--paid")) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err
    assert answering.main(argv(folders, "--fake", setup="nothing")) == 1
    assert NAME in capsys.readouterr().err
    assert not (folders.root / "answers").exists()


def test_without_leave_to_pay_nothing_is_sent(tmp_path, monkeypatch, answering, capsys):
    made = Folders(tmp_path)
    monkeypatch.setattr("mp4.chunking.count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr("mp4.registry.STEmbedder", lambda name: HashEmbedder())
    made.label(monkeypatch, paid=True)
    assert answering.main(argv(made)) == 0
    assert "Nothing was sent" in capsys.readouterr().out
    assert not (tmp_path / "answers").exists()


def test_only_the_setup_scored_on_the_held_out_half_answers_it(folders, answering, capsys):
    (folders.root / "runs.json").write_text('[{"setup": "semantic-bm25"}]', encoding="utf-8")
    (folders.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    assert answering.main(argv(folders, "--half", "held_out")) == 1
    assert "no held-out run of fixed-bm25" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        answering.main(argv(folders, "--fake", "--half", "held_out"))


@pytest.fixture
def scored(tmp_path, monkeypatch, answering):
    """The setup as it was scored on the held-out half, and a stand-in for the paid model."""
    made = Folders(tmp_path)
    monkeypatch.setattr("mp4.chunking.count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr("mp4.registry.STEmbedder", lambda name: HashEmbedder())
    for half in ("tune", "held_out"):
        made.label(monkeypatch, half, paid=True)
    monkeypatch.setattr(held_out_module, "current_commit", lambda: "c0ffee")
    answering.GUARD.write_text("[]", encoding="utf-8")
    [setup] = [s for s in load_grid(GRID) if experiment_id(s) == NAME]
    heldout(setup, inputs=made.inputs(stand_in=False), guard=answering.GUARD, out=tmp_path / "held")
    monkeypatch.setattr(answering, "OpenAILLM", lambda settings, meter: answering._StandIn())
    made.held = ["--half", "held_out", "--paid"]
    return made


def listed(answering) -> list[dict]:
    [run] = json.loads(answering.GUARD.read_text(encoding="utf-8"))
    return run["answers"]


def not_asked(monkeypatch, answering) -> None:
    monkeypatch.setattr(answering, "OpenAILLM", lambda *args: pytest.fail("a client was made"))


def test_the_answers_to_the_held_out_half_are_listed_with_its_run(scored, answering, capsys):
    assert answering.main(argv(scored, "--half", "held_out")) == 0
    assert listed(answering) == []  # an estimate is no answer
    assert answering.main(argv(scored, *scored.held)) == 0
    assert "Commit" in capsys.readouterr().out
    path = scored.root / "answers" / f"{NAME}.held_out.json"
    [entry] = listed(answering)
    assert entry["file"] == path.as_posix() and entry["commit"] == "c0ffee"
    assert re.match(r"\d{4}-\d\d-\d\dT", entry["date"]) and entry["forced_because"] is None
    made_from = load_answers(path).made_from
    assert entry["made_from"].items() <= made_from.items()
    assert entry["made_from"].keys() == {"prompt", "message", "reply", "server", "model"}
    assert answering.main(argv(scored, *scored.held)) == 0  # nothing is left to answer
    assert listed(answering) == [entry]


def test_a_file_in_the_repository_is_listed_without_the_folders_of_this_computer(
    scored, answering, monkeypatch
):
    monkeypatch.setattr(held_out_module, "ROOT", scored.root.resolve())
    assert answering.main(argv(scored, *scored.held)) == 0
    assert listed(answering)[0]["file"] == f"answers/{NAME}.held_out.json"
    assert answering.main(argv(scored, *scored.held)) == 0 and len(listed(answering)) == 1


@pytest.mark.parametrize("other", ["folder", "prompt", "file removed"])
def test_other_answers_to_the_held_out_half_need_a_reason_and_are_listed(
    scored, answering, monkeypatch, tmp_path, capsys, other
):
    assert answering.main(argv(scored, *scored.held)) == 0
    first, more = listed(answering), []
    if other == "file removed":
        (scored.root / "answers" / f"{NAME}.held_out.json").unlink()
    else:
        more = ["-o", str(tmp_path / "again")]
    if other == "prompt":
        (tmp_path / "answer_v9.md").write_text("Other rules.", encoding="utf-8")
        monkeypatch.setattr("mp4.answers.PROMPT", tmp_path / "answer_v9.md")
    with monkeypatch.context() as patch:
        not_asked(patch, answering)
        for reason in ([], ["--force", " "]):
            assert answering.main(argv(scored, *scored.held, *more, *reason)) == 1
            error = capsys.readouterr().err
            assert "--force" in error and first[0]["file"] in error
    assert listed(answering) == first
    forced = argv(scored, *scored.held, *more, "--force", "The first prompt was cut off.")
    assert answering.main(forced) == 0
    assert answering.main(forced) == 0  # the same command goes on, and is not another set
    assert [a["forced_because"] for a in listed(answering)] == [
        None, "The first prompt was cut off."]  # fmt: skip
    assert listed(answering)[0] == first[0]


def test_only_the_settings_that_were_scored_answer_the_held_out_half(
    scored, answering, monkeypatch, tmp_path, capsys
):
    not_asked(monkeypatch, answering)
    other = grid_file(tmp_path / "g", retriever__kind=["bm25"])
    fewer = {**SETTINGS.model_dump(), "top_k": 3}
    (tmp_path / "g" / "base.yaml").write_text(json.dumps(fewer), encoding="utf-8")
    [setup] = load_grid(other)
    assert experiment_id(setup) == NAME
    before = answering.GUARD.read_bytes()
    for more in ([], ["--force", "Fewer passages."]):
        assert answering.main([str(other), *argv(scored, *scored.held, *more)[1:]]) == 1
        assert "other settings" in capsys.readouterr().err
    assert answering.GUARD.read_bytes() == before


def test_answers_that_stopped_before_the_first_go_on_and_are_listed_once(
    scored, answering, monkeypatch, capsys
):
    with monkeypatch.context() as patch:
        patch.setattr(answering, "OpenAILLM", lambda *args: FakeLLM([CapReached("cap")]))
        assert answering.main(argv(scored, *scored.held)) == 1
    assert "same command continues" in capsys.readouterr().err and len(listed(answering)) == 1
    assert answering.main(argv(scored, *scored.held)) == 0
    assert len(listed(answering)) == 1


def test_answers_that_cannot_be_saved_are_not_listed(scored, answering, monkeypatch, capsys):
    (scored.root / "answers").write_text("A file, and not a folder.", encoding="utf-8")
    assert answering.main(argv(scored, *scored.held)) == 1
    assert listed(answering) == []
    (scored.root / "answers").unlink()
    assert answering.main(argv(scored, *scored.held)) == 0
    # A file of another prompt is never written over, whatever the reason.
    monkeypatch.setattr("mp4.answers.PROMPT", scored.papers.parent / "answer_v9.md")
    (scored.root / "answer_v9.md").write_text("Other rules.", encoding="utf-8")
    assert answering.main(argv(scored, *scored.held, "--force", "Why.")) == 1
    assert "another prompt" in capsys.readouterr().err and len(listed(answering)) == 1


@pytest.mark.parametrize("stop", [OSError("disk full"), KeyboardInterrupt()])
def test_answers_whose_first_save_fails_are_not_listed(scored, answering, monkeypatch, stop):
    path, real = scored.root / "answers" / f"{NAME}.held_out.json", os.replace

    def replace(source, target):
        if Path(target) == path:
            raise stop
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        assert answering.main(argv(scored, *scored.held)) in (1, 130)
    assert listed(answering) == [] and not path.exists()
    assert answering.main(argv(scored, *scored.held)) == 0  # with no reason to give
    assert [a["forced_because"] for a in listed(answering)] == [None]


def test_answers_that_are_there_and_not_listed_are_listed_and_kept(scored, answering):
    path = scored.root / "answers" / f"{NAME}.held_out.json"
    assert answering.main(argv(scored, *scored.held)) == 0
    run = json.loads(answering.GUARD.read_text(encoding="utf-8"))
    run[0]["answers"] = []  # as if it stopped between the two files
    answering.GUARD.write_text(json.dumps(run), encoding="utf-8")
    before = path.read_bytes()
    assert answering.main(argv(scored, *scored.held)) == 0
    assert len(listed(answering)) == 1 and path.read_bytes() == before


def test_a_reason_is_for_the_held_out_half_only(folders, answering, capsys):
    with pytest.raises(SystemExit):
        answering.main(argv(folders, "--fake", "--force", "Why."))
    assert "--force is for" in capsys.readouterr().err
