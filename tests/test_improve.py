import json
import re

import pytest
from test_experiment import BASE, GRID, MINILM, Folders, Judge, grid_file, result, script

from mp4.experiment import experiment_id, load_grid
from mp4.improve import Trial, improve, load_trials, reachable, with_change, write_log
from mp4.registry import with_stand_ins

ROOT = GRID.parents[2]
HYBRID = BASE.changed(retriever={"kind": "hybrid"})
FROM = {"labels": "1", "questions": "1"}


def scored(settings=HYBRID, **figures):
    fields = {"config": settings, "made_from": FROM, **figures}
    return result(experiment_id(settings), **fields)


def alpha(value: float) -> Trial:
    return Trial(change={"retriever.alpha": value}, reason=f"Try {value}.")


def rerank(model: str = "m") -> Trial:
    return Trial(change={"reranker.model": model}, reason="Reorder.")


@pytest.mark.parametrize(
    ("after", "kept"),
    [
        ({"ndcg": 0.81, "mrr": 0.1}, True),
        ({"mrr": 0.71}, True),
        ({}, False),  # a tie in both
        ({"mrr": 0.69}, False),
        ({"ndcg": 0.79, "mrr": 0.99}, False),
        ({"ndcg": 0.8 + 1e-13, "mrr": 0.6}, False),  # equal but for rounding, so MRR decides
        ({"ndcg": 0.8 - 1e-13, "mrr": 0.8}, True),
    ],
)
def test_a_trial_is_kept_only_when_ndcg_rises_or_ties_with_a_higher_mrr(after, kept):
    [decision] = improve(scored(), [alpha(0.3)], lambda settings: scored(settings, **after))
    assert decision.kept is kept


def test_every_decision_holds_the_change_its_reason_and_each_metric_before_and_after():
    found = improve(scored(), [alpha(0.3)], lambda s: scored(s, ndcg=0.75, mrr=0.8))
    [decision] = found
    assert decision.kept is False and decision.reason == "Try 0.3."
    assert decision.change == "retriever.alpha 0.5 to 0.3"
    assert decision.setup_before == experiment_id(HYBRID) and "a0.3" in decision.setup_after
    assert decision.before == {"ndcg@5": 0.8, "mrr": 0.7, "recall@5": 0.9, "precision@5": 0.6}
    assert decision.after == {**decision.before, "ndcg@5": 0.75, "mrr": 0.8}
    assert decision.delta == pytest.approx(
        {"ndcg@5": -0.05, "mrr": 0.1, "recall@5": 0, "precision@5": 0}
    )


def test_each_trial_changes_the_setup_kept_so_far():
    asked = []
    figures = {0.3: 0.82, 0.7: 0.81}

    def by_alpha(settings):
        asked.append(experiment_id(settings))
        ndcg = figures[settings.retriever.alpha] + (0.05 if settings.reranker.model else 0)
        return scored(settings, ndcg=ndcg)

    made = improve(scored(), [alpha(0.3), alpha(0.7), rerank()], by_alpha)
    assert [d.kept for d in made] == [True, False, True]
    assert made[1].before["ndcg@5"] == 0.82 and made[2].before["ndcg@5"] == 0.82
    assert asked[-1] == f"fixed-hybrid-a0.3-{MINILM}-top20-m"
    # Whatever was kept on the way, the setups to label beforehand included it.
    assert set(asked) <= {experiment_id(s) for s in reachable(HYBRID, [alpha(0.3), alpha(0.7),
                                                                       rerank()])}  # fmt: skip


def test_a_change_to_what_is_there_already_is_a_tie():
    [decision] = improve(scored(), [alpha(0.5)], lambda s: scored(s))
    assert not decision.kept and decision.change == "retriever.alpha 0.5, as it was"
    dense, equal = scored(BASE), {"retriever.kind": "hybrid", "retriever.alpha": 0.5}
    [decision] = improve(dense, [Trial(change=equal, reason="r")], lambda s: scored(s))
    assert decision.change == "retriever.kind dense to hybrid, retriever.alpha 0.5"


@pytest.mark.parametrize("side", ["before", "after"])
def test_a_passage_outside_the_pool_is_refused_and_not_decided(side):
    base = scored(outside_pool=2 if side == "before" else 0)
    ran = []

    def score(settings):
        ran.append(settings)
        return scored(settings, ndcg=0.9, outside_pool=1)

    with pytest.raises(ValueError, match="never labelled"):
        improve(base, [alpha(0.3), alpha(0.7)], score)
    assert len(ran) == (0 if side == "before" else 1)


@pytest.mark.parametrize(
    ("other", "message"),
    [
        ({"half": "held_out"}, "held-out"),
        ({"made_from": {**FROM, "labels": "2"}}, "other labels"),
        ({"made_from": {**FROM, "questions": "2"}}, "other questions"),
        ({"made_from": {}}, "other labels and questions"),
    ],
)
def test_results_that_do_not_compare_are_refused(other, message):
    with pytest.raises(ValueError, match=message):
        improve(scored(), [alpha(0.3)], lambda s: scored(s, ndcg=0.9, **other))
    if "half" in other:
        with pytest.raises(ValueError, match=message):
            improve(scored(**other), [alpha(0.3)], scored)


def used(settings, revision="a1", device="cuda:0"):
    """The models of a result, each at this revision."""
    names = {"reranker": settings.reranker.model}
    if settings.retriever.kind != "bm25":
        names["embedder"] = settings.embedder.model
    return {role: {"name": name, "revision": revision, "device": device}
            for role, name in names.items() if name}  # fmt: skip


def test_results_of_two_revisions_of_a_model_are_not_compared():
    base = scored(models=used(HYBRID))
    with pytest.raises(ValueError, match=f"embedder.*{MINILM}.*a1.*{MINILM}.*b2"):
        improve(base, [alpha(0.3)], lambda s: scored(s, models=used(s, "b2")))

    def score(settings):  # the reranker was updated between two trials that share it
        old = settings.retriever.alpha == 0.5
        made = used(settings, "r1" if old else "r2")
        made["embedder"]["revision"] = "a1"
        return scored(settings, ndcg=0.9, models=made)

    with pytest.raises(ValueError, match="reranker.*m at r1.*m at r2"):
        improve(base, [rerank(), alpha(0.3)], score)


def test_another_embedding_model_is_not_compared():
    other = HYBRID.changed(embedder={"model": "other"})
    with pytest.raises(ValueError, match=f"embedder.*{MINILM}.*other"):
        improve(scored(models=used(HYBRID)), [alpha(0.3)],
                lambda s: scored(other, models=used(other)))  # fmt: skip


def test_a_change_of_reranker_or_kind_of_search_is_what_a_trial_is_for():
    bm25 = BASE.changed(retriever={"kind": "bm25"})
    hybrid = Trial(change={"retriever.kind": "hybrid"}, reason="r")
    made = improve(scored(bm25, models=used(bm25)), [hybrid, rerank("m"), rerank("n")],
                   lambda s: scored(s, ndcg=0.9, mrr=0.8, models=used(s)))  # fmt: skip
    assert len(made) == 3


def test_a_trial_on_another_device_is_decided_with_a_warning(caplog):
    improve(scored(models=used(HYBRID)), [alpha(0.3)],
            lambda s: scored(s, models=used(s, device="cpu")))  # fmt: skip
    [warning] = caplog.records
    assert "cuda:0" in warning.message and "cpu" in warning.message


def test_the_reachable_setups_are_those_of_every_way_the_trials_can_end():
    found = [experiment_id(s) for s in reachable(HYBRID, [alpha(0.3), alpha(0.5), rerank("a"),
                                                          rerank("b")])]  # fmt: skip
    assert len(found) == len(set(found)) == 6  # two weights, with no reranker or one of two


def test_a_trial_changes_only_the_search(tmp_path):
    for change in ({"chunker.size": 100}, {"embedder.model": "x"}, {"top_k": 3}, {}):
        with pytest.raises(ValueError):
            Trial(change=change, reason="r")
    with pytest.raises(ValueError):
        Trial(change={"retriever.alpha": 0.3}, reason=" ")
    with pytest.raises(ValueError, match="alfa"):
        with_change(HYBRID, Trial(change={"retriever.alfa": 0.3}, reason="r"))


def test_the_trials_file_starts_with_the_weights_and_then_the_rerankers_over_the_top_20():
    trials = load_trials(ROOT / "config" / "experiments" / "trials.yaml")
    assert [t.change.get("retriever.alpha") for t in trials[:3]] == [0.3, 0.5, 0.7]
    assert [t.change["reranker.model"] for t in trials[3:5]] == [
        "cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base",
    ]  # fmt: skip
    for kind in ("bm25", "dense", "hybrid"):
        for setup in reachable(BASE.changed(retriever={"kind": kind}), trials[:5]):
            assert setup.reranker.pool == 20


# --- The log

# As it is before the first entry.
LOG = """\
# Iteration log

| Date | Run | Change | Reason | Before | After | Delta | Kept |
| --- | --- | --- | --- | --- | --- | --- | --- |
"""


def rows(path) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [[c.strip() for c in line.strip("|").split(" | ")] for line in lines[4:]]


def test_a_new_log_starts_with_the_head_of_the_table(tmp_path):
    path = tmp_path / "log.md"
    write_log(path, "run-1", [], "2026-01-02")
    assert path.read_text(encoding="utf-8") == LOG


def test_entries_are_written_from_the_decisions_and_never_twice(tmp_path):
    path = tmp_path / "log.md"
    path.write_text(LOG.rstrip("\n"), encoding="utf-8")  # as an editor may leave it
    trial = Trial(change={"retriever.alpha": 0.3}, reason="Terms | names\nmatter.")
    made = improve(scored(), [trial, alpha(0.7)], lambda s: scored(s, ndcg=0.85))
    assert write_log(path, "run-1", made, "2026-01-02") == 2
    first = path.read_text(encoding="utf-8")
    assert write_log(path, "run-1", made, "2026-01-03") == 0
    assert path.read_text(encoding="utf-8") == first
    assert write_log(path, "run-2", made, "2026-01-03") == 2
    found = rows(path)
    assert len(found) == 4 and all(len(r) == 8 for r in found)
    date, run, change, reason, before, after, delta, kept = found[0]
    assert (date, run, kept) == ("2026-01-02", "run-1", "yes") and found[1][-1] == "no"
    assert "retriever.alpha 0.5 to 0.3" in change and experiment_id(HYBRID) in change
    assert reason == "Terms / names matter."
    assert "NDCG@5 0.8000" in before and "NDCG@5 0.8500" in after and "NDCG@5 +0.0500" in delta
    for cell in (before, after, delta):
        assert all(name in cell for name in ("MRR", "Recall@5", "Precision@5"))


def test_a_log_that_cannot_be_written_stays_whole(tmp_path, monkeypatch):
    path = tmp_path / "log.md"
    path.write_text(LOG, encoding="utf-8")
    made = improve(scored(), [alpha(0.3)], scored)

    def refused(*args):
        raise PermissionError("open elsewhere")

    with monkeypatch.context() as patch:
        patch.setattr("mp4.files.REPLACE_WAIT_S", 0.01)
        patch.setattr("mp4.files.os.replace", refused)
        with pytest.raises(PermissionError):
            write_log(path, "run-1", made, "2026-01-02")
    assert path.read_text(encoding="utf-8") == LOG and len(list(tmp_path.iterdir())) == 1
    assert write_log(path, "run-1", made, "2026-01-02") == 1


def test_a_file_that_is_not_the_log_is_left_alone(tmp_path):
    path = tmp_path / "log.md"
    path.write_text("# Something else\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not an iteration log"):
        write_log(path, "run-1", [], "2026-01-02")
    assert path.read_text(encoding="utf-8") == "# Something else\n"


# --- The script


def test_the_script_scores_the_grid_tries_the_trials_and_logs_them_once(
    tmp_path, monkeypatch, capsys
):
    folders = Folders(tmp_path)
    folders.label(monkeypatch)
    (folders.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    module = script("evaluate")
    grid = grid_file(tmp_path / "g", retriever__kind=["bm25"])
    monkeypatch.setattr(module, "LOG", tmp_path / "ITERATION_LOG.md")
    monkeypatch.setattr(module, "FINAL", tmp_path / "config" / "final.yaml")
    trials, out = ROOT / "config" / "experiments" / "trials.yaml", tmp_path / "run-9"
    argv = [str(grid), "-p", str(folders.papers), "-q", str(folders.questions),
            "-l", str(folders.labels), "-o", str(out), "--fake", "--trials", str(trials)]  # fmt: skip
    labelling = script("make_labels")
    monkeypatch.setattr(labelling, "_StandIn", lambda: Judge(0))  # so the best setup stays the best
    extension = [str(folders.papers), "-q", str(folders.questions), "-o", str(folders.labels),
                 "--fake", "--extend", str(grid), "--setup", "fixed-bm25", "--trials", str(trials),
                 "--reason", "The trials."]  # fmt: skip
    assert labelling.main(extension) == 0
    capsys.readouterr()
    assert module.main(argv) == 0
    printed = capsys.readouterr().out
    assert len(re.findall(r"^ *(?:kept|dropped): ", printed, re.MULTILINE)) == 9
    assert "End of the trials: " in printed
    log = out / "ITERATION_LOG.md"  # a run without models does not write in the kept one
    assert not module.LOG.exists() and len(rows(log)) == 9 and rows(log)[0][1] == "run-9"
    # The setup that they end with is a grid of its own, with the same name as in the results.
    ended = re.search(r"End of the trials: (\S+)", printed)[1]
    assert [experiment_id(s) for s in with_stand_ins(load_grid(out / "final.yaml"))] == [ended]
    assert not module.FINAL.exists()
    before = log.read_bytes()
    assert module.main(argv) == 0 and log.read_bytes() == before
    with pytest.raises(SystemExit):
        module.main([*[a for a in argv if a != "--fake"], "--held-out", "x"])


def test_a_refused_trial_says_how_to_label_it_and_logs_nothing(tmp_path, monkeypatch, capsys):
    folders = Folders(tmp_path)
    folders.write_pdf("more.pdf", [f"Part {n} of the roof has a door." for n in range(40)])
    folders.label(monkeypatch)
    module = script("evaluate")
    trials, out = tmp_path / "trials.yaml", tmp_path / "out"
    one = {"change": {"reranker.model": "some/model"}, "reason": "r"}
    trials.write_text(json.dumps({"trials": [one]}), encoding="utf-8")
    argv = [str(GRID), "-p", str(folders.papers), "-q", str(folders.questions),
            "-l", str(folders.labels), "-o", str(out), "--fake", "--trials", str(trials)]  # fmt: skip
    assert module.main(argv) == 1
    error = capsys.readouterr().err
    assert "never labelled" in error and "make_labels.py" in error
    grid, tried = re.escape(str(GRID)), re.escape(str(trials))  # a Windows path has backslashes
    assert re.search(rf"--extend {grid} --setup \S+ --trials {tried} --reason TEXT", error)
    assert not (out / "ITERATION_LOG.md").exists()
