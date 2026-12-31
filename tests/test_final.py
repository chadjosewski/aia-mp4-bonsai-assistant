"""The setup that the trials end with, written as a grid of one for the scripts that follow."""

from argparse import Namespace

import pytest
from test_experiment import BASE, GRID, script
from test_improve import scored

from mp4.experiment import experiment_id, load_grid
from mp4.improve import Trial, improve, write_final
from mp4.registry import with_stand_ins

# A setup that no grid file lists: another weight and a reranker.
FINAL = BASE.changed(
    retriever={"kind": "hybrid", "alpha": 0.3},
    embedder={"model": "all-mpnet-base-v2"},
    reranker={"model": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
)
NAME = experiment_id(FINAL)
BASE_FILE = GRID.parents[1] / "baseline.yaml"


def decisions(alpha=0.3):
    trial = Trial(change={"retriever.alpha": alpha}, reason="r")
    hybrid = BASE.changed(retriever={"kind": "hybrid"})
    return improve(scored(hybrid), [trial], lambda s: scored(s, ndcg=0.9))


def written(path, settings=FINAL, run="run-001", base=BASE_FILE, **options) -> str:
    made = options.pop("decisions", decisions())
    write_final(path, settings, base=base, run=run, decisions=made, **options)
    return path.read_text(encoding="utf-8")


def test_the_file_is_a_grid_of_the_one_setup_and_says_where_it_came_from(tmp_path):
    (tmp_path / "config").mkdir()
    base = tmp_path / "config" / "baseline.yaml"
    base.write_bytes(BASE_FILE.read_bytes())
    text = written(tmp_path / "config" / "final.yaml", base=base)
    assert load_grid(tmp_path / "config" / "final.yaml") == [FINAL]
    head = [line for line in text.splitlines() if line.startswith("#")]
    said = "\n".join(head)
    assert "run-001" in said and NAME in said
    assert "kept: retriever.alpha 0.5 to 0.3" in said
    assert str(tmp_path) not in text and str(GRID.parents[2]) not in text
    assert "base: baseline.yaml" in text  # beside it, as the grid of the run names it


def test_a_file_of_another_run_is_written_over_only_when_asked(tmp_path):
    path = tmp_path / "final.yaml"
    first = written(path)
    assert written(path) == first  # the same run again
    for other in ({"run": "run-002"}, {"decisions": decisions(0.7)}, {"settings": BASE}):
        with pytest.raises(ValueError, match="--replace-final"):
            written(path, **other)
        assert path.read_text(encoding="utf-8") == first
    assert "run-002" in written(path, run="run-002", replace=True)


def test_a_setup_that_the_file_could_not_give_back_is_not_written(tmp_path):
    odd = BASE.changed(retriever={"alpha": 0.9})  # dense search does not use a weight
    with pytest.raises(ValueError, match="cannot"):
        written(tmp_path / "final.yaml", settings=odd)
    assert not (tmp_path / "final.yaml").exists()


def test_stand_ins_of_a_setup_that_has_them_are_the_same():
    once = with_stand_ins([FINAL])
    assert with_stand_ins(once) == once


@pytest.mark.parametrize("fake", [False, True])
def test_only_a_run_with_models_writes_among_the_settings(tmp_path, monkeypatch, fake):
    module = script("evaluate")
    monkeypatch.setattr(module, "FINAL", tmp_path / "config" / "final.yaml")
    args = Namespace(fake=fake, out=tmp_path / "run-001", grid=GRID, replace_final=False)
    module._write_final(args, FINAL, decisions())
    assert module.FINAL.exists() is not fake
    assert (args.out / "final.yaml").exists() is fake


@pytest.mark.parametrize("below", ["", "experiments"])
def test_a_run_without_models_is_never_sent_to_the_settings_folder(tmp_path, monkeypatch, below):
    module = script("evaluate")
    monkeypatch.setattr(module, "FINAL", tmp_path / "config" / "final.yaml")
    monkeypatch.setattr(module, "_run", lambda args: pytest.fail("ran"))
    argv = [str(GRID), "-p", "p", "-q", "q", "-o", str(tmp_path / "config" / below), "--fake"]
    with pytest.raises(SystemExit):
        module.main(argv)


class Found(Exception):
    pass


def found(*given, **more):
    raise Found(given)


@pytest.fixture
def final(tmp_path):
    written(tmp_path / "final.yaml")
    return tmp_path / "final.yaml"


def test_answer_questions_finds_the_setup(final, monkeypatch, tmp_path):
    module = script("answer_questions")
    monkeypatch.setattr(module, "Inputs", found)
    args = Namespace(grid=final, setup=NAME, fake=False, paid=False, half="tune",
                     papers=tmp_path, questions=tmp_path, labels=tmp_path, not_covered=None,
                     out=tmp_path)  # fmt: skip
    with pytest.raises(Found):
        module._run(args)


def test_measure_performance_finds_the_setup(final, monkeypatch, tmp_path):
    module = script("measure_performance")
    monkeypatch.setattr(module, "_compared", found)
    args = Namespace(grid=final, setup=NAME, fake=False, paid=False, runs=[],
                     out=tmp_path / "performance.json")  # fmt: skip
    with pytest.raises(Found) as reached:
        module._run(args)
    assert reached.value.args[0][1] == FINAL


def test_make_labels_extends_for_the_setup(final):
    args = Namespace(extend=final, fake=False, setup=NAME, trials=None)
    assert script("make_labels")._to_label(args) == [FINAL]


def test_evaluate_scores_the_setup_on_the_held_out_half(final, monkeypatch, tmp_path, capsys):
    module = script("evaluate")
    monkeypatch.setattr(module, "heldout", found)
    monkeypatch.setattr(module, "Inputs", lambda *a, **k: None)
    args = Namespace(grid=final, trials=None, fake=False, paid=False, held_out=NAME, force=None,
                     single_facts=None, corpus=None, fresh_replies=False, out=tmp_path, papers=tmp_path,
                     questions=tmp_path, labels=tmp_path)  # fmt: skip
    with pytest.raises(Found) as reached:
        module._run(args)
    assert reached.value.args[0][0] == FINAL


def test_a_stand_in_setup_comes_back_under_its_name(tmp_path):
    word_search = BASE.changed(retriever={"kind": "bm25"})
    [stand_in] = with_stand_ins([word_search])  # which names a stand-in that it does not use
    written(tmp_path / "final.yaml", settings=stand_in)
    assert with_stand_ins(load_grid(tmp_path / "final.yaml")) == [stand_in]
