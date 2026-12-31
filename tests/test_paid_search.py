"""What is known of paid searches beforehand and afterwards, and what one that fails costs."""

import json
from types import SimpleNamespace

import pytest
from test_experiment import BASE, GRID, Folders, grid_file, result, saved
from test_llm_rerank import (
    FAILURES,
    GPT,
    NAME,
    RERANKED,
    answer_argv,
    evaluate_argv,
    extending,
    found,
    gpt,
    loaded,
    made,
    measure_argv,
    order,
    places,
    ready,
    writer,
)

from mp4 import charts, performance
from mp4 import heldout as held_out_module
from mp4.answers import load_answers
from mp4.experiment import load_grid, load_result, run_grid
from mp4.heldout import heldout
from mp4.improve import Trial, paid_trials, write_final
from mp4.llm import BadReply, CapReached, FakeLLM, LLMError, Refused, UsageMeter
from mp4.questions import SingleFact
from mp4.repeats import compare_repeats
from mp4.rerank import RerankError, UnusableOrder

__all__ = ["gpt", "ready", "writer"]  # fixtures
FACT = SingleFact(question="Which side?", answer="x", quote="swings to the side", section_ids=["s"])


def test_the_replies_that_are_saved_already_are_still_found(tmp_path):
    """They were paid for: another key or another word in the request would lose them all."""
    places(made(order(3), folder=tmp_path))
    [path] = tmp_path.iterdir()
    assert path.stem == "8c878081259e25ab68ff098d4e836edbd98a7ba98f953563745d6977bb3ac7d1"


# --- A repeat has to be one


def pair(folder, first, second, settings=RERANKED):
    return [
        saved(folder / f"{n}.json", result(config=settings, saved_replies=count))
        for n, count in enumerate((first, second))
    ]


def test_a_repeat_with_a_gpt_model_has_to_ask_it_again(tmp_path):
    assert compare_repeats(*pair(tmp_path, 70, 0)).passed
    for count in (70, 1, None):  # None: a file from before this was recorded
        with pytest.raises(ValueError, match="--fresh-replies"):
            compare_repeats(*pair(tmp_path, 0, count))
    assert compare_repeats(*pair(tmp_path, None, None, BASE)).passed


def test_a_result_says_how_many_orders_were_saved_ones(ready, gpt, monkeypatch, capsys):
    module = loaded("evaluate", ready, monkeypatch)
    paths = []
    for name, more in (("one", []), ("two", []), ("three", ["--fresh-replies"])):
        out = ready.root / name
        assert module.main([*evaluate_argv(ready, "--paid", *more), "-o", str(out)]) == 0
        paths.append(out / f"{NAME}.json")
    results = [load_result(p) for p in paths]
    # The very first query is asked before the clock counts, so the first question finds it saved.
    assert [r.saved_replies for r in results] == [1, 3, 0]
    assert results[0].made_from == results[1].made_from == results[2].made_from
    with pytest.raises(ValueError, match="--fresh-replies"):
        compare_repeats(paths[0], paths[1])
    assert compare_repeats(paths[1], paths[2]).passed


def test_a_result_without_a_gpt_model_says_nothing_about_replies(tmp_path, monkeypatch):
    folders = Folders(tmp_path)
    folders.label(monkeypatch)
    setup = BASE.changed(retriever={"kind": "bm25"}, embedder={"model": "hash-bow-256"})
    [made_now] = run_grid([setup], inputs=folders.inputs(), out=tmp_path / "out")
    assert made_now.saved_replies is None


def test_fresh_replies_are_not_for_a_folder_with_other_results_or_for_trials(
    ready, gpt, monkeypatch, capsys
):
    module = loaded("evaluate", ready, monkeypatch)
    assert module.main(evaluate_argv(ready, "--paid")) == 0
    count = len(gpt.calls)
    assert module.main(evaluate_argv(ready, "--paid", "--fresh-replies")) == 1
    assert "new folder" in capsys.readouterr().err and len(gpt.calls) == count
    fresh = [*evaluate_argv(ready, "--paid", "--fresh-replies"), "-o", str(ready.root / "new")]
    assert module.main(fresh) == 0
    assert module.main(fresh) == 0  # one that stopped can go on
    with pytest.raises(SystemExit):
        module.main([*fresh, "--trials", "t.yaml"])


# --- The held-out half


def test_a_single_fact_that_cannot_be_searched_does_not_use_up_the_half(ready, gpt, monkeypatch):
    ready.label(monkeypatch, "held_out", paid=True)
    guard = ready.root / "runs.json"
    guard.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(held_out_module, "current_commit", lambda: "c0ffee")
    real = type(gpt).structured

    def fails_on_the_fact(self, prompt, *args, **kwargs):
        if prompt.endswith(FACT.question):
            raise CapReached("cap")
        return real(self, prompt, *args, **kwargs)

    def score():
        inputs = ready.inputs(stand_in=False, paid=True, single_facts=[FACT],
                              meter=UsageMeter(ready.root / "u.json"), replies=ready.saved)  # fmt: skip
        return heldout(ready.setup, inputs=inputs, guard=guard, out=ready.root / "held")

    with monkeypatch.context() as patch:
        patch.setattr(type(gpt), "structured", fails_on_the_fact)
        with pytest.raises(CapReached):
            score()
    assert json.loads(guard.read_text(encoding="utf-8")) == []
    assert score().single_facts and len(gpt.calls) == 4  # nothing is paid for after the record
    assert len(json.loads(guard.read_text(encoding="utf-8"))) == 1


# --- Said and refused beforehand


def trial(**change) -> Trial:
    return Trial(change={k.replace("__", "."): v for k, v in change.items()}, reason="r")


@pytest.mark.parametrize(
    ("grid", "trials", "count"),
    [
        ([BASE], [trial(retriever__alpha=0.3), trial(reranker__model="m")], 0),
        ([BASE], [trial(reranker__model=GPT), trial(retriever__alpha=0.3)], 2),  # if it is kept
        ([BASE], [trial(retriever__alpha=0.3), trial(reranker__model=GPT)], 1),
        ([BASE, RERANKED], [trial(retriever__alpha=0.3), trial(reranker__model="m")], 1),
    ],
)
def test_the_trials_that_may_search_with_a_paid_model_are_counted(grid, trials, count):
    assert len(paid_trials(grid, trials)) == count


def used(ready, tokens=3_000_000) -> None:
    usage = {"input_tokens": tokens, "output_tokens": 1, "calls": []}
    (ready.root / "usage.json").write_text(json.dumps(usage), encoding="utf-8")


def test_evaluate_says_what_it_may_pay_for_before_the_first_search(ready, gpt, monkeypatch, capsys):
    used(ready)
    gpt.failure = CapReached("cap")
    module = loaded("evaluate", ready, monkeypatch)
    trials = ready.root / "trials.yaml"
    change = {"retriever.kind": "hybrid"}
    trials.write_text(json.dumps({"trials": [{"change": change, "reason": "r"}]}), encoding="utf-8")
    assert module.main(evaluate_argv(ready, "--paid", "--trials", str(trials))) == 1
    said = capsys.readouterr().out
    assert "At most 6 paid searches" in said and "4,000,000 input tokens left" in said
    assert module.main(evaluate_argv(ready, "--paid", "--fresh-replies")) == 1
    assert "At most 4 paid searches" in capsys.readouterr().out


def test_an_extension_says_what_it_may_pay_for_before_the_first_search(
    ready, gpt, monkeypatch, capsys
):
    used(ready)
    gpt.failure = CapReached("cap")
    module = loaded("make_labels", ready, monkeypatch)
    assert module.main(extending(ready, "--paid-search")) == 1
    said = capsys.readouterr().out
    assert "At most 3 paid searches" in said and "4,000,000 input tokens left" in said


def test_the_held_out_half_says_what_it_may_pay_for(ready, gpt, monkeypatch, caplog):
    ready.label(monkeypatch, "held_out", paid=True)
    gpt.failure = CapReached("cap")
    module = loaded("evaluate", ready, monkeypatch)
    module.GUARD.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(held_out_module, "current_commit", lambda: "c0ffee")
    assert module.main(evaluate_argv(ready, "--paid", "--held-out", NAME)) == 1
    assert "At most 3 paid searches" in caplog.text
    assert module.GUARD.read_text(encoding="utf-8") == "[]"


@pytest.mark.parametrize("case", ["leave", "key"])
def test_a_trial_that_cannot_be_paid_for_is_refused_before_the_grid_is_run(
    ready, monkeypatch, capsys, case
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    module = loaded("evaluate", ready, monkeypatch)
    monkeypatch.setattr(module, "run_grid", lambda *a, **k: pytest.fail("ran the grid"))
    ready.grid = grid_file(ready.root / "h", retriever__kind=["bm25"])
    more = ["--trials", str(GRID.parent / "trials.yaml"), *(["--paid"] if case == "key" else [])]
    assert module.main(evaluate_argv(ready, *more)) == 1
    printed = capsys.readouterr()
    assert ("OPENAI_API_KEY" if case == "key" else "--paid") in printed.err
    assert "paid searches" not in printed.out


def test_a_free_run_says_nothing_about_paying(ready, monkeypatch, capsys):
    ready.grid = grid_file(ready.root / "h", retriever__kind=["bm25"])
    assert loaded("evaluate", ready, monkeypatch).main(evaluate_argv(ready)) == 0
    assert "paid" not in capsys.readouterr().out


# --- One question whose passages cannot be put in order


def test_only_the_question_is_at_fault_when_its_order_is_refused_or_unusable():
    for replies in ([Refused("no", "refused (400)")], [BadReply("x", "cut off")], [order(9)] * 2):
        with pytest.raises(UnusableOrder):
            places(made(*replies), found())
    with pytest.raises(RerankError) as error:
        places(made(LLMError("away", "away")))
    assert not isinstance(error.value, UnusableOrder)


class Faulty:
    """Fails for one question and orders the passages of the rest."""

    def __init__(self, gpt, monkeypatch, name, failure):
        real = type(gpt).structured

        def structured(self, prompt, *args, **kwargs):
            if name in prompt:
                if isinstance(failure, Exception):
                    raise failure
                return args[1].model_validate(failure)
            return real(self, prompt, *args, **kwargs)

        monkeypatch.setattr(type(gpt), "structured", structured)


QUESTION_FAULTS = [Refused("said: A roof", "refused (400)"), BadReply("x", "cut off"), order(99)]


@pytest.mark.parametrize("failure", QUESTION_FAULTS, ids=["refused", "bad reply", "bad order"])
def test_a_question_without_an_order_is_a_failed_answer_and_the_run_goes_on(
    ready, gpt, writer, monkeypatch, capsys, failure
):
    Faulty(gpt, monkeypatch, "About tune-1?", failure)
    module = loaded("answer_questions", ready, monkeypatch)
    monkeypatch.setattr(module, "OpenAILLM", lambda *a: writer)
    assert module.main(answer_argv(ready, "--paid")) == 0
    printed = capsys.readouterr().out
    assert "2 answered" in printed and "1 failed" in printed and "roof" not in printed
    saved_now = load_answers(ready.root / "out" / f"{NAME}.tune.json").answers
    assert [a.error is None for a in saved_now] == [True, False, True]
    assert GPT in saved_now[1].error


def test_refusals_of_every_question_still_stop_the_run(ready, gpt, writer, monkeypatch, capsys):
    gpt.failure = Refused("no", "refused (400)")
    module = loaded("answer_questions", ready, monkeypatch)
    monkeypatch.setattr(module, "OpenAILLM", lambda *a: writer)
    assert module.main(answer_argv(ready, "--paid")) == 1
    assert "3 questions in a row were refused" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["About tune-0?", "About tune-1?"])  # the first warms up too
def test_a_question_without_an_order_is_timed_and_counted_as_failed(
    ready, gpt, writer, monkeypatch, name
):
    argv = measure_argv(ready)
    Faulty(gpt, monkeypatch, name, order(99))
    module = loaded("measure_performance", ready, monkeypatch)
    monkeypatch.setattr(module, "OpenAILLM", lambda *a: writer)
    assert module.main([*argv, "--paid"]) == 1  # not every question got an answer
    data = json.loads((ready.root / "performance.json").read_text(encoding="utf-8"))
    assert data["failed"] == 1


def test_the_time_of_a_failed_search_is_the_searchs(monkeypatch):
    class Clock:
        now = 0.0

        def perf_counter(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(performance, "time", clock)

    class Search:
        settings = BASE

        def retrieve(self, query, top_k=None):
            clock.now += 3.0
            raise UnusableOrder("no order")

    timed = performance.ask_all(["a?"], Search(), FakeLLM([]))
    assert (timed.retrieval, timed.answer, timed.failed) == ([3.0], [0.0], 1)


@pytest.mark.parametrize("failure", FAILURES, ids=lambda e: type(e).__name__)
def test_a_service_that_gives_out_is_no_failed_answer(ready, gpt, writer, monkeypatch, failure):
    gpt.failure = failure
    module = loaded("answer_questions", ready, monkeypatch)
    monkeypatch.setattr(module, "OpenAILLM", lambda *a: writer)
    assert module.main(answer_argv(ready, "--paid")) == 1
    assert not (ready.root / "out" / f"{NAME}.tune.json").exists()


# --- The final setup


def test_no_weight_is_written_where_the_base_file_has_one(tmp_path):
    base = tmp_path / "base.yaml"
    weighted = BASE.changed(retriever={"kind": "hybrid", "document_weight": 0.4})
    base.write_text(weighted.model_dump_json(), encoding="utf-8")
    without = weighted.changed(retriever={"document_weight": 0})
    write_final(tmp_path / "final.yaml", without, base=base, run="r", decisions=[])
    assert load_grid(tmp_path / "final.yaml") == [without]


def test_the_charts_refuse_answers_made_by_other_reranking_rules():
    source = SimpleNamespace(final=result(config=RERANKED, made_from={"reranking": "one"}))
    check = charts._Source._refuse_other_origin
    check(source, "a.json", RERANKED, {"reranking": "one"}, ())
    for made_from in ({"reranking": "two"}, {}):
        with pytest.raises(ValueError, match="other reranking"):
            check(source, "a.json", RERANKED, made_from, ())
