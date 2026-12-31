"""The charts, over invented results that are saved as the real runs save theirs."""

import itertools
import math

import pytest
from matplotlib.text import Text
from test_experiment import GRID, Folders, script

from mp4 import charts
from mp4.answers import AnswerFile, SavedAnswer, load_answers
from mp4.charts import ChartsRefused, make_all
from mp4.experiment import ExperimentResult, best, experiment_id, load_grid, load_result
from mp4.files import save_json
from mp4.improve import improve, kept_setup, load_trials, with_change, write_log
from mp4.judge import (
    STAND_IN_JUDGE,
    AnswerScore,
    ScoredAnswer,
    ScoreFile,
    answer_hash,
    averages,
)
from mp4.registry import with_stand_ins
from mp4.relevance import STAND_IN

TRIALS = GRID.parent / "trials.yaml"
NAMES = [
    "01_metrics_heatmap",
    "02_dimension_impact",
    "03_before_after",
    "04_answer_radar",
    "05_latency",
    "06_alpha_sweep",
]
QUESTIONS = 50
# What the invented trials end with, a setup that the grid does not hold.
KEPT = "recursive-hybrid-a0.3-all-mpnet-base-v2-top20-ms-marco-MiniLM-L-6-v2"


# --- Invented results


def figures(settings) -> dict[str, float]:
    """Made up, with one best setup, a trial that helps and trials that do not."""
    ndcg = {"fixed": 0.66, "recursive": 0.71, "semantic": 0.69}[settings.chunker.kind]
    ndcg += {"bm25": -0.05, "dense": 0.0, "hybrid": 0.05}[settings.retriever.kind]
    ndcg += 0.02 if "mpnet" in settings.embedder.model else 0.0
    if settings.retriever.kind == "hybrid":
        ndcg += {0.3: 0.015, 0.5: 0.0, 0.7: -0.02}[settings.retriever.alpha]
    if settings.reranker.model:
        ndcg += 0.04 if "MiniLM" in settings.reranker.model else 0.03
    return {
        "ndcg@5": ndcg,
        "mrr": ndcg - 0.04,
        "recall@5": ndcg + 0.07,
        "precision@5": ndcg - 0.17,
    }


def made_from(settings) -> dict[str, str]:
    return {
        "settings": f"settings of {experiment_id(settings)}",
        "questions": "q",
        "labels": f"labels of {settings.chunker.kind}",
        "index": f"index of {settings.index_key()}",
        "models": "real",
    }


def result(settings, number=QUESTIONS, **changes) -> ExperimentResult:
    median = {"bm25": 4.0, "dense": 14.0, "hybrid": 19.0}[settings.retriever.kind]
    median += 900.0 if settings.reranker.model else 0.0
    query = {
        "relevant": 4,
        "metrics": {},
        "latency_ms": median,
        "retrieved": [],
        "outside_pool": 0,
    }
    fields = {
        "experiment_id": experiment_id(settings),
        "half": "tune",
        "config": settings,
        "metrics": figures(settings),
        "latency_ms": {"median": median, "p95": 1.6 * median},
        "machine": {"processor": "invented", "device": "cpu"},
        "query_results": [{"id": f"q{n}", **query} for n in range(number)],
        "outside_pool": 0,
        "made_from": made_from(settings),
        **changes,
    }
    return ExperimentResult(**fields)


def save(folder, made: ExperimentResult, name=None) -> None:
    save_json(folder / f"{name or made.experiment_id}.json", made.model_dump(mode="json"))


def saved_answers(settings, number=QUESTIONS) -> list[SavedAnswer]:
    return [
        SavedAnswer(id=f"q{n}", question="w", answer=f"{n} by {experiment_id(settings)}")
        for n in range(number)
    ]


def answers_file(folder, settings, **changes) -> None:
    file = AnswerFile(
        **{
            "setup": experiment_id(settings),
            "config": settings,
            "asked": "tune",
            "made_from": {**made_from(settings), "model": "invented-model"},
            "expected": QUESTIONS,
            "answers": saved_answers(settings),
            **changes,
        }
    )
    save_json(folder / "answers" / f"{file.setup}.tune.json", file.model_dump(mode="json"))


def scores_file(folder, settings, asked="tune", judge="invented-judge", missing=0, prefix="q"):
    made = [
        ScoredAnswer(
            id=f"{prefix}{n}",
            source="model",
            score=AnswerScore(
                relevance=5,
                accuracy=4 + (n % 2),
                completeness=3 + (n % 2),
                citation_quality=4,
                reasons="Invented.",
            ),
            made_from={"answer": answer_hash(saved)},
        )
        for n, saved in enumerate(saved_answers(settings)[: QUESTIONS - missing])
    ]
    setup = experiment_id(settings)
    file = ScoreFile(
        setup=setup,
        asked=asked,
        judge=judge,
        averages=averages(made, QUESTIONS),
        unscored={f"q{n}": "bad reply" for n in range(QUESTIONS - missing, QUESTIONS)},
        scores=made,
    )
    save_json(folder / "scores" / f"{setup}.{asked}.scores.json", file.model_dump(mode="json"))


def performance_file(folder, settings, **changes) -> None:
    spread = {
        "retrieval": {"mean": 0.02, "median": 0.02, "worst": 0.06},
        "answer": {"mean": 1.9, "median": 1.7, "worst": 4.2},
        "total": {"mean": 1.92, "median": 1.72, "worst": 4.26},
    }
    data = {
        "setup": experiment_id(settings),
        "config": settings.model_dump(),
        "stand_in": False,
        "machine": {"processor": "invented", "device": "cpu"},
        "models": {},
        "questions": QUESTIONS,
        "question_ids": [f"q{n}" for n in range(QUESTIONS)],
        "made_from": made_from(settings),
        "failed": 0,
        "seconds_per_question": spread,
        **changes,
    }
    save_json(folder / "performance.json", data)


def write_results(folder, *, stand_in=False, log=True, **changes):
    """A run's folder as the scripts leave it, with one origin for all that is in it.

    Returns the decisions, and the setup that the trials end with.
    """

    def scored(settings):
        origin = made_from(settings) | ({"models": STAND_IN} if stand_in else {})
        made = result(settings, **{"made_from": origin, **changes})
        save(folder, made)
        return made

    base = best([scored(s) for s in load_grid(GRID)])
    decisions = improve(base, load_trials(TRIALS), scored)
    final = load_result(folder / f"{kept_setup(base, decisions)}.json")
    answers_file(folder, final.config, made_from={**final.made_from, "model": "invented-model"})
    scores_file(folder, final.config, judge=STAND_IN_JUDGE if stand_in else "invented-judge")
    performance_file(folder, final.config, stand_in=stand_in, made_from=final.made_from)
    if log:
        where = folder / "ITERATION_LOG.md" if stand_in else charts.LOG
        write_log(where, folder.name, decisions, "2026-01-02")
    return decisions, final.config


@pytest.fixture(autouse=True)
def kept_log(tmp_path, monkeypatch):
    monkeypatch.setattr(charts, "LOG", tmp_path / "ITERATION_LOG.md")
    return charts.LOG


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "results"
    _, final = write_results(folder)
    assert experiment_id(final) == KEPT
    return folder


@pytest.fixture
def final():
    [base] = [s for s in load_grid(GRID) if experiment_id(s) == KEPT.split("-top")[0].replace(
        "a0.3", "a0.5")]  # fmt: skip
    return base.changed(
        retriever={"alpha": 0.3}, reranker={"model": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
    )


@pytest.fixture
def notice(tmp_path):
    path = tmp_path / "NOTICE.md"
    path.write_text("from the book, version v9.8.7, commit `abc`.\n", encoding="utf-8")
    return path


@pytest.fixture
def drawn(monkeypatch):
    """What each chart wrote, and the figures themselves."""
    seen = {}
    real = charts._save

    def keep(figure, path):
        real(figure, path)
        texts = [t for t in figure.findobj(Text) if t.get_visible() and t.get_text().strip()]
        seen[path.stem] = (figure, texts)

    monkeypatch.setattr(charts, "_save", keep)
    return seen


def words(drawn, name) -> str:
    return " ".join(" ".join(t.get_text() for t in drawn[name][1]).split())


# --- All six


def test_invented_results_give_six_charts_and_alt_text_for_each(results, notice, tmp_path):
    made = make_all(results, tmp_path / "out", notice=notice)
    assert [p.name for p in made] == [f"{n}.png" for n in NAMES]
    assert all(p.read_bytes().startswith(b"\x89PNG") and p.stat().st_size > 1000 for p in made)
    text = (tmp_path / "out" / "charts.md").read_text(encoding="utf-8")
    assert all(f"{n}.png" in text for n in NAMES)
    assert "v9.8.7" in text


def test_the_same_input_gives_the_same_bytes(results, notice, tmp_path):
    one = make_all(results, tmp_path / "one", notice=notice)
    two = make_all(results, tmp_path / "two", notice=notice)
    assert [p.read_bytes() for p in one] == [p.read_bytes() for p in two]


def test_every_chart_says_what_how_many_and_of_which_edition(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    for name in NAMES:
        said = words(drawn, name)
        assert f"{QUESTIONS} tuning-half questions" in said, name
        assert "book edition v9.8.7" in said, name
        assert "held-out" not in said and "STAND-IN" not in said, name


def test_text_is_at_least_9_points_and_inside_the_picture(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    for name, (figure, texts) in drawn.items():
        renderer = figure.canvas.get_renderer()
        width, height = figure.canvas.get_width_height()
        assert figure.get_figwidth() <= 7.5, "wider would be shrunk on the page"
        for text in texts:
            assert text.get_fontsize() >= 9, (name, text.get_text())
            box = text.get_window_extent(renderer)
            assert box.x0 >= -1 and box.x1 <= width + 1, (name, text.get_text())
            assert box.y0 >= -1 and box.y1 <= height + 1, (name, text.get_text())


def test_row_labels_do_not_run_into_each_other(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    for name, (figure, _) in drawn.items():
        renderer = figure.canvas.get_renderer()
        for axes in figure.axes:
            boxes = [t.get_window_extent(renderer) for t in axes.get_yticklabels() if t.get_text()]
            boxes.sort(key=lambda b: b.y0)
            for lower, upper in itertools.pairwise(boxes):
                assert axes.name == "polar" or lower.y1 <= upper.y0 + 1, name


def test_the_heatmap_prints_each_value_and_names_each_target(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[0])
    for setup in load_grid(GRID):
        for value in figures(setup).values():
            assert f"{value:.3f}" in said
        assert experiment_id(setup) in said.replace("- ", "-")  # long names are wrapped
    for target in ("> 0.80", "> 0.60", "> 0.70", "> 0.75"):
        assert target in said


def test_a_dimension_is_the_mean_over_its_setups_and_bm25_has_no_embedder(
    results, notice, tmp_path, drawn
):
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[1])
    mpnet = [s for s in load_grid(GRID) if "mpnet" in s.embedder.model]
    mean = sum(figures(s)["ndcg@5"] for s in mpnet) / len(mpnet)
    assert f"{mean:.3f}" in said
    assert "6 setups" in said and "3 setups" in said and "BM25" in said
    assert "target > 0.75" in said


def test_before_and_after_prints_each_delta_and_tells_kept_from_dropped(
    results, notice, tmp_path, drawn
):
    decisions, _ = write_results(results)
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[2])
    assert {d.kept for d in decisions} == {True, False}
    for d in decisions:
        for delta in d.delta.values():
            assert f"{delta:+.3f}" in said
    assert said.count("KEPT") >= sum(d.kept for d in decisions)
    assert "dropped" in said and "target > 0.75" in said
    assert "reranker none to ms-marco-MiniLM-L-6-v2" in said.replace("- ", "-")
    figure, _ = drawn[NAMES[2]]
    after = {
        (line.get_marker(), line.get_markerfacecolor())
        for line in figure.axes[0].lines
        if line.get_gid() in ("kept", "dropped")
    }
    assert len({marker for marker, _ in after}) == 2, "shape, and not colour alone"


def test_the_radar_prints_the_four_averages(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[3])
    for value in ("5.00", "4.50", "3.50", "4.00"):
        assert value in said
    assert "target: above 4" in said and "invented-judge" in said


def test_latency_draws_the_5_second_target(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[4])
    assert "target: at most 5 s" in said and "4.26" in said
    assert f"All {QUESTIONS} measured questions got an answer." in said


def test_latency_says_how_many_questions_got_no_answer(results, final, notice, tmp_path, drawn):
    made = load_result(results / f"{KEPT}.json").made_from
    performance_file(results, final, made_from=made, failed=2)
    make_all(results, tmp_path / "out", notice=notice)
    assert f"2 of the {QUESTIONS} measured questions got no answer" in words(drawn, NAMES[4])


def test_the_sweep_has_the_three_weights_and_the_targets(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    said = words(drawn, NAMES[5])
    for weight in ("0.3", "0.5", "0.7"):
        assert weight in said
    assert "target > 0.80" in said


def test_the_targets_are_those_of_the_rest_of_the_code():
    assert charts.TARGET_S == script("measure_performance").TARGET_S
    assert charts.TARGETS == {"ndcg@5": 0.75, "mrr": 0.70, "recall@5": 0.80, "precision@5": 0.60}


# --- What is missing or does not fit


def refused(results, out, notice, **options) -> ChartsRefused:
    with pytest.raises(ChartsRefused) as error:
        make_all(results, out, notice=notice, **options)
    return error.value


def test_a_missing_trial_refuses_its_charts_and_names_the_file(results, notice, tmp_path):
    out = tmp_path / "out"
    make_all(results, out, notice=notice)
    missing = with_change(best([result(s) for s in load_grid(GRID)]).config,
                          load_trials(TRIALS)[0])  # fmt: skip
    (results / f"{experiment_id(missing)}.json").unlink()
    error = refused(results, out, notice)
    # Without a trial the setup that they end with is not known, so 04 and 05 go too.
    assert set(error.refused) == set(NAMES[2:])
    assert all(f"{experiment_id(missing)}.json" in why for why in error.refused.values())
    assert [p.stem for p in error.made] == NAMES[:2]
    # The chart of an earlier run does not stay behind as if it were of this one.
    assert not (out / f"{NAMES[2]}.png").exists()
    assert f"{experiment_id(missing)}.json" in (out / "charts.md").read_text(encoding="utf-8")


def test_a_missing_setup_of_the_grid_refuses_and_names_the_file(results, notice, tmp_path):
    (results / "fixed-bm25.json").unlink()
    error = refused(results, tmp_path / "out", notice)
    assert {NAMES[0], NAMES[1]} <= set(error.refused)
    assert "fixed-bm25.json" in error.refused[NAMES[0]]


@pytest.mark.parametrize(
    ("remove", "chart", "named"),
    [("scores", NAMES[3], "tune.scores.json"), ("performance.json", NAMES[4], "performance.json")],
)
def test_missing_scores_or_times_are_refused(results, notice, tmp_path, remove, chart, named):
    for path in results.rglob("*"):
        if path.is_file() and (path.name == remove or path.parent.name == remove):
            path.unlink()
    error = refused(results, tmp_path / "out", notice)
    assert list(error.refused) == [chart] and named in error.refused[chart]


def test_answers_without_scores_are_not_averaged_over(results, notice, tmp_path, final):
    scores_file(results, final, missing=2)
    error = refused(results, tmp_path / "out", notice)
    assert "48 of 50" in error.refused[NAMES[3]]


def test_held_out_numbers_are_never_drawn(results, notice, tmp_path, final):
    before = [p.read_bytes() for p in make_all(results, tmp_path / "one", notice=notice)]
    setup = load_grid(GRID)[0]
    save(results, result(setup, half="held_out"), name=f"{experiment_id(setup)}.held_out-1")
    scores_file(results, final, asked="held_out")
    after = [p.read_bytes() for p in make_all(results, tmp_path / "two", notice=notice)]
    assert before == after
    save(results, result(setup, half="held_out"))  # under the name that a tuning result has
    assert "held-out" in refused(results, tmp_path / "three", notice).refused[NAMES[0]]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"made_from": {"questions": "other", "labels": "labels of fixed"}}, "questions"),
        ({"made_from": {"questions": "q", "labels": "other"}}, "labels"),
        ({"number": 49}, "number of questions"),
    ],
)
def test_results_that_do_not_compare_are_refused(results, notice, tmp_path, changes, message):
    save(results, result(load_grid(GRID)[0], **changes))
    assert message in refused(results, tmp_path / "out", notice).refused[NAMES[0]]


def test_a_file_that_does_not_load_is_named(results, notice, tmp_path):
    (results / "fixed-bm25.json").write_text("{}", encoding="utf-8")
    assert "fixed-bm25.json" in refused(results, tmp_path / "out", notice).refused[NAMES[0]]


def test_the_book_edition_is_not_made_up(results, tmp_path):
    empty = tmp_path / "empty.md"
    empty.write_text("No edition here.", encoding="utf-8")
    with pytest.raises(ValueError, match="empty.md"):
        make_all(results, tmp_path / "out", notice=empty)


def test_one_run_folder_is_found_and_several_need_one_to_be_named(tmp_path, notice):
    root = tmp_path / "results"
    write_results(root / "run-001")
    assert len(make_all(root, tmp_path / "out", notice=notice)) == 6
    write_results(root / "run-002")
    with pytest.raises(ValueError, match="run-001.*run-002") as error:
        make_all(root, tmp_path / "out", notice=notice)
    # Which run is meant is a mistake of the command, so the charts that are there stay.
    assert not isinstance(error.value, ChartsRefused)
    assert (tmp_path / "out" / f"{NAMES[0]}.png").exists()
    assert len(make_all(root, tmp_path / "out", notice=notice, run="run-002")) == 6
    with pytest.raises(ValueError, match="run-003"):
        make_all(root, tmp_path / "out", notice=notice, run="run-003")


# --- Everything comes from one run, and shows the setup that the trials end with


def test_scores_and_times_of_another_run_are_not_borrowed(tmp_path, notice):
    root = tmp_path / "results"
    write_results(root / "run-001")
    write_results(root / "run-002")
    for path in [*(root / "run-002").glob("*/*"), root / "run-002" / "performance.json"]:
        path.unlink()
    for path in (root / "run-001").glob("*/*"):  # nor what lies beside the runs
        copy = root / path.parent.name / path.name
        copy.parent.mkdir(exist_ok=True)
        copy.write_bytes(path.read_bytes())
    error = refused(root, tmp_path / "out", notice, run="run-002")
    assert list(error.refused) == [NAMES[3], NAMES[4]]
    assert all("run-002" in why and "missing" in why for why in error.refused.values())


@pytest.mark.parametrize(
    ("chart", "write", "changes", "named"),
    [
        (3, scores_file, {"prefix": "x"}, ["x0"]),
        (3, answers_file, {"answers": []}, ["0 questions", "50"]),
        (3, answers_file, {"made_from": {"index": "other"}}, ["settings", "index", "models"]),
        (4, performance_file, {"questions": 3}, ["3 questions", "50"]),
        (4, performance_file, {"question_ids": [f"x{n}" for n in range(50)]}, ["x0"]),
        (4, performance_file, {"made_from": {}}, ["questions", "labels", "index"]),
    ],
)
def test_what_does_not_fit_the_results_is_refused_and_named(
    results, notice, tmp_path, final, chart, write, changes, named
):
    write(results, final, **changes)
    error = refused(results, tmp_path / "out", notice)
    assert list(error.refused) == [NAMES[chart]]
    assert all(word in error.refused[NAMES[chart]] for word in named)


@pytest.mark.parametrize(
    ("chart", "write", "part"),
    [
        *((3, answers_file, part) for part in ("settings", "index", "models")),
        # An answer does not depend on the labels, and its file does not say which there were.
        *((4, performance_file, part) for part in ("settings", "index", "models", "labels")),
    ],
)
def test_one_changed_origin_is_the_one_that_is_named(
    results, notice, tmp_path, final, chart, write, part
):
    write(results, final, made_from={**made_from(final), part: "other"})
    why = refused(results, tmp_path / "out", notice).refused[NAMES[chart]]
    assert f"other {part} than" in why and KEPT in why


@pytest.mark.parametrize(("chart", "write"), [(3, answers_file), (4, performance_file)])
def test_other_settings_under_the_same_name_are_refused(
    results, notice, tmp_path, final, chart, write
):
    config = final.changed(llm={"model": "another-model"}).model_dump()
    write(results, final, config=config)
    assert "llm.model" in refused(results, tmp_path / "out", notice).refused[NAMES[chart]]


def test_times_with_another_revision_of_a_model_are_refused(results, notice, tmp_path, final):
    use = {"name": "m", "revision": "b2", "device": "cpu"}
    performance_file(results, final, models={"embedder": use})
    assert "revision" in refused(results, tmp_path / "out", notice).refused[NAMES[4]]


def test_scores_of_other_answers_than_the_saved_ones_are_refused(results, notice, tmp_path, final):
    answers = saved_answers(final)
    answers[7] = answers[7].model_copy(update={"answer": "Changed since."})
    answers_file(results, final, answers=answers)
    assert "q7" in refused(results, tmp_path / "out", notice).refused[NAMES[3]]


def test_scores_and_times_of_a_setup_that_was_not_kept_are_refused(
    results, notice, tmp_path, drawn
):
    other = load_grid(GRID)[0]
    # Beside those of the kept setup they are only passed over.
    answers_file(results, other)
    scores_file(results, other)
    make_all(results, tmp_path / "out", notice=notice)
    for name in (NAMES[3], NAMES[4]):
        assert KEPT in words(drawn, name).replace("- ", "-")
    (results / "scores" / f"{KEPT}.tune.scores.json").unlink()
    performance_file(results, other)
    error = refused(results, tmp_path / "out", notice)
    assert list(error.refused) == [NAMES[3], NAMES[4]]
    for why, file in zip(error.refused.values(), ("tune.scores.json", "performance.json"),
                         strict=True):  # fmt: skip
        assert KEPT in why and experiment_id(other) in why and file in why


def test_naming_a_setup_does_not_override_the_one_that_was_kept(results, notice, tmp_path):
    assert len(make_all(results, tmp_path / "out", notice=notice, setup=KEPT)) == 6
    error = refused(results, tmp_path / "out", notice, setup="fixed-bm25")
    assert list(error.refused) == [NAMES[3], NAMES[4]]
    assert all("fixed-bm25" in why and KEPT in why for why in error.refused.values())


# --- The trials as the log has them


def test_trials_that_the_log_tells_otherwise_are_refused(results, notice, tmp_path, kept_log):
    log = kept_log.read_text(encoding="utf-8")
    lines = log.splitlines(keepends=True)
    changes = {
        "Kept": log.replace("| yes |", "| no |", 1),
        "After": log.replace("NDCG@5 0.7950", "NDCG@5 0.7951", 1),
        "no row": "".join(lines[:-1]),
        "Change": "".join([*lines[:4], lines[5], lines[4], *lines[6:]]),
    }
    for named, text in changes.items():
        assert text != log, named
        kept_log.write_text(text, encoding="utf-8")
        error = refused(results, tmp_path / "out", notice)
        assert list(error.refused) == [NAMES[2]]
        assert named in error.refused[NAMES[2]] and "ITERATION_LOG.md" in error.refused[NAMES[2]]


def test_a_trial_that_is_gone_from_the_file_is_missed(results, notice, tmp_path):
    fewer = tmp_path / "trials.yaml"
    trials = [t.model_dump() for t in load_trials(TRIALS)]
    save_json(fewer, {"trials": trials[:-1]})  # JSON is YAML too
    error = refused(results, tmp_path / "out", notice, trials=fewer)
    assert list(error.refused) == [NAMES[2]] and "gpt-5.4-mini" in error.refused[NAMES[2]]


def test_only_stand_in_trials_may_be_without_a_row(tmp_path, notice, kept_log):
    write_results(tmp_path / "run-001", log=False)
    assert "ITERATION_LOG.md" in refused(tmp_path / "run-001", tmp_path / "o", notice).refused[
        NAMES[2]]  # fmt: skip
    write_log(kept_log, "run-9", [], "2026-01-02")
    assert "run-001" in refused(tmp_path / "run-001", tmp_path / "o", notice).refused[NAMES[2]]
    decisions, _ = write_results(tmp_path / "run-002", stand_in=True, log=False)
    assert len(make_all(tmp_path / "run-002", tmp_path / "o", notice=notice)) == 6
    # A row that is there has to be right for stand-in data too.
    wrong = [decisions[0].model_copy(update={"kept": False})]
    write_log(tmp_path / "run-002" / "ITERATION_LOG.md", "run-002", wrong, "2026-01-02")
    assert "Kept" in refused(tmp_path / "run-002", tmp_path / "o", notice).refused[NAMES[2]]


# --- What charts.md says


def alt_texts(out) -> list[str]:
    parts = (out / "charts.md").read_text(encoding="utf-8").split("## ")[1:]
    return [part.split("\n\n", 1)[1].strip() for part in parts]


def test_every_alt_text_says_when_the_data_is_stand_in(tmp_path, notice, results):
    write_results(tmp_path / "run-001", stand_in=True)
    make_all(tmp_path / "run-001", tmp_path / "made-up", notice=notice)
    texts = alt_texts(tmp_path / "made-up")
    assert len(texts) == 6 and all(t.startswith("STAND-IN DATA") for t in texts)
    make_all(results, tmp_path / "real", notice=notice)
    assert not any("STAND-IN" in t for t in alt_texts(tmp_path / "real"))


def test_no_local_path_reaches_the_file(results, notice, tmp_path):
    missing = refused(results, tmp_path / "out", notice, trials=tmp_path / "gone.yaml")
    assert set(missing.refused) == set(NAMES[2:])
    gone_base = tmp_path / "grid.yaml"
    gone_base.write_text("base: gone/baseline.yaml\nvary: {}\n", encoding="utf-8")
    texts = [(tmp_path / "out" / "charts.md").read_text(encoding="utf-8")]
    refused(results, tmp_path / "out", notice, grid=gone_base)
    texts.append((tmp_path / "out" / "charts.md").read_text(encoding="utf-8"))
    for path in [*results.rglob("*.json"), charts.LOG]:
        kept = path.read_bytes()
        for broken in (None, b"{"):
            path.unlink() if broken is None else path.write_bytes(broken)
            refused(results, tmp_path / "out", notice)
            texts.append((tmp_path / "out" / "charts.md").read_text(encoding="utf-8"))
            assert path.name in texts[-1]
        path.write_bytes(kept)
    for text in texts:
        assert str(tmp_path) not in text and str(charts.ROOT) not in text
    assert "gone.yaml" in texts[0] and "grid.yaml" in texts[1] and "baseline.yaml" in texts[1]


@pytest.mark.parametrize(("file", "hit"), [("trials", NAMES[2:]), ("grid", NAMES)])
def test_malformed_yaml_refuses_the_charts_that_need_it_and_names_the_file(
    results, notice, tmp_path, file, hit
):
    out = tmp_path / "out"
    make_all(results, out, notice=notice)
    broken = tmp_path / f"broken-{file}.yaml"
    broken.write_text("trials:\n  - {change: [\n", encoding="utf-8")
    error = refused(results, out, notice, **{file: broken})
    assert list(error.refused) == hit
    assert all(f"broken-{file}.yaml" in why and "line 3" in why for why in error.refused.values())
    assert [p.stem for p in error.made] == [n for n in NAMES if n not in hit]
    assert not any((out / f"{name}.png").exists() for name in hit)


# --- How they look


def test_no_label_of_the_radar_crosses_its_ring(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    figure, _ = drawn[NAMES[3]]
    [radar] = [a for a in figure.axes if a.name == "polar"]
    (cx, cy), (edge, _) = radar.transData.transform([(0, 0), (0, radar.get_ylim()[1])])
    renderer = figure.canvas.get_renderer()
    labels = [t for t in radar.get_xticklabels() if t.get_text()]
    assert len(labels) == 4
    for label in labels:
        box = label.get_window_extent(renderer)
        near = (min(max(cx, box.x0), box.x1), min(max(cy, box.y0), box.y1))
        assert math.dist(near, (cx, cy)) > edge - cx + 4, label.get_text()


def test_no_marker_at_the_end_of_a_scale_is_cut(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    for name in (NAMES[3], NAMES[4]):
        lines = [line for axes in drawn[name][0].axes for line in axes.lines]
        circles = [line for line in lines if line.get_marker() == "o"]
        assert circles and not any(line.get_clip_on() for line in circles), name


def test_the_numbers_of_the_radar_scale_lie_over_its_lines(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    [radar] = [a for a in drawn[NAMES[3]][0].axes if a.name == "polar"]
    numbers = [t for t in radar.texts if t.get_text() in "12345"]
    assert len(numbers) == 5
    assert min(t.get_zorder() for t in numbers) > max(line.get_zorder() for line in radar.lines)
    assert all(t.get_bbox_patch() is not None for t in numbers)


def test_the_titles_of_the_timing_panels_are_on_the_left(results, notice, tmp_path, drawn):
    make_all(results, tmp_path / "out", notice=notice)
    for axes in drawn[NAMES[4]][0].axes:
        assert axes.get_title(loc="left") and not axes.get_title(loc="right")


def test_the_title_is_bold_and_the_lines_under_it_are_not_and_nothing_is_on_them(
    results, notice, tmp_path, drawn
):
    make_all(results, tmp_path / "out", notice=notice)
    for name, (figure, texts) in drawn.items():
        renderer = figure.canvas.get_renderer()
        title, under = figure.texts[:2]
        assert title.get_fontweight() == "bold" and under.get_fontweight() == "normal"
        assert "book edition" in under.get_text() and "book edition" not in title.get_text()
        boxes = [t.get_window_extent(renderer) for t in (title, under)]
        assert boxes[0].y0 >= boxes[1].y1, name
        for text in texts:
            if text not in (title, under):
                assert text.get_window_extent(renderer).y1 <= boxes[1].y0, (name, text.get_text())


# --- What the real scripts save


def test_the_files_of_runs_without_models_are_read_and_marked(tmp_path, monkeypatch, notice, drawn):
    folders = Folders(tmp_path)
    folders.label(monkeypatch)
    where = ["-p", str(folders.papers), "-q", str(folders.questions)]
    # The weights only: a reranker finds passages that these few labels do not cover.
    weights = tmp_path / "weights.yaml"
    trials = [t.model_dump() for t in load_trials(TRIALS) if "retriever.alpha" in t.change]
    save_json(weights, {"trials": trials})  # JSON is YAML too
    for name in ("first", "second"):
        code = script("evaluate").main(
            [
                str(GRID),
                *where,
                "-l",
                str(folders.labels),
                "-o",
                str(tmp_path / name),
                "--fake",
                "--trials",
                str(weights),
            ]
        )
        assert code == 0
    results = tmp_path / "first"
    # The kept setup, from the grid of one that the trials end with.
    grid = results / "final.yaml"
    [setup] = [experiment_id(s) for s in with_stand_ins(load_grid(grid))]
    answer = script("answer_questions")
    assert answer.main([str(grid), setup, *where, "-l", str(folders.labels),
                        "-o", str(results / "answers"), "--fake"]) == 0  # fmt: skip
    [saved] = (results / "answers").glob("*.json")
    assert load_answers(saved).setup == setup
    assert script("judge_answers").main(
        [str(saved), *where, "-o", str(results / "scores"), "--fake"]
    ) == 0  # fmt: skip
    measure = script("measure_performance")
    measure.main([str(grid), setup, *where, "--runs", str(results / f"{setup}.json"),
                  str(tmp_path / "second" / f"{setup}.json"),
                  "-o", str(results / "performance.json"), "--fake"])  # fmt: skip
    assert len(make_all(results, tmp_path / "out", notice=notice, trials=weights)) == 6
    for name in NAMES:
        assert "STAND-IN" in words(drawn, name), name
    log = results / "ITERATION_LOG.md"
    log.write_text(log.read_text(encoding="utf-8").replace("retriever.alpha 0", "alpha 0", 1))
    assert "Change" in refused(results, tmp_path / "out", notice, trials=weights).refused[NAMES[2]]


def test_the_script_says_what_was_refused(results, notice, tmp_path, capsys):
    run = script("make_charts").main
    argv = [str(results), "-o", str(tmp_path / "out"), "--notice", str(notice)]
    assert run(argv) == 0
    assert "01_metrics_heatmap.png" in capsys.readouterr().out
    (results / "performance.json").unlink()
    assert run(argv) == 1
    assert "performance.json" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"metrics": {"mrr": 0.5}}, "ndcg@5"), ({"latency_ms": {"median": 1.0}}, "p95")],
)
def test_a_figure_that_a_file_lacks_is_named_and_not_guessed(
    results, notice, tmp_path, changes, message
):
    save(results, result(load_grid(GRID)[0], **changes))
    why = refused(results, tmp_path / "out", notice).refused[NAMES[0]]
    assert message in why and ".json" in why


def test_times_without_every_part_are_refused(results, notice, tmp_path, final):
    performance_file(results, final, seconds_per_question={})
    error = refused(results, tmp_path / "out", notice)
    assert list(error.refused) == [NAMES[4]] and "total" in error.refused[NAMES[4]]
