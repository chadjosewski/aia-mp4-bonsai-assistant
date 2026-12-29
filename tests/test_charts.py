"""The charts, over invented results that are saved as the real runs save theirs."""

import itertools

import pytest
from matplotlib.text import Text
from test_experiment import GRID, Folders, script

from mp4 import charts
from mp4.answers import load_answers
from mp4.charts import ChartsRefused, make_all
from mp4.experiment import ExperimentResult, best, experiment_id, load_grid
from mp4.files import save_json
from mp4.improve import improve, load_trials, with_change
from mp4.judge import AnswerScore, ScoredAnswer, ScoreFile, averages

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
BEST = "recursive-hybrid-a0.5-all-mpnet-base-v2"
LONGEST = "recursive-hybrid-a0.3-all-mpnet-base-v2-top20-ms-marco-MiniLM-L-6-v2"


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
        "made_from": {
            "questions": "q",
            "labels": f"labels of {settings.chunker.kind}",
            "models": "real",
        },
        **changes,
    }
    return ExperimentResult(**fields)


def save(folder, made: ExperimentResult, name=None) -> None:
    save_json(folder / f"{name or made.experiment_id}.json", made.model_dump(mode="json"))


def scores_file(folder, setup=BEST, asked="tune", judge="invented-judge", missing=0):
    made = [
        ScoredAnswer(
            id=f"q{n}",
            source="model",
            score=AnswerScore(
                relevance=5,
                accuracy=4 + (n % 2),
                completeness=3 + (n % 2),
                citation_quality=4,
                reasons="Invented.",
            ),
            made_from={},
        )
        for n in range(QUESTIONS - missing)
    ]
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
        "questions": QUESTIONS,
        "failed": 0,
        "seconds_per_question": spread,
        **changes,
    }
    save_json(folder / "performance.json", data)


def write_results(folder, **changes):
    """A results folder as a whole run leaves it. Returns the setup that the trials end with."""
    grid = load_grid(GRID)
    made = [result(s, **changes) for s in grid]
    for each in made:
        save(folder, each)

    def score(settings):
        save(folder, result(settings, **changes))
        return result(settings, **changes)

    base = best(made)
    decisions = improve(base, load_trials(TRIALS), score)
    kept = next(d.setup_after for d in reversed(decisions) if d.kept)
    scores_file(folder, setup=kept)
    performance_file(folder, base.config)
    return decisions


@pytest.fixture
def results(tmp_path):
    folder = tmp_path / "results"
    write_results(folder)
    return folder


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
    decisions = write_results(results)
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


def refused(results, out, notice) -> ChartsRefused:
    with pytest.raises(ChartsRefused) as error:
        make_all(results, out, notice=notice)
    return error.value


def test_a_missing_trial_refuses_its_charts_and_names_the_file(results, notice, tmp_path):
    out = tmp_path / "out"
    make_all(results, out, notice=notice)
    missing = with_change(best([result(s) for s in load_grid(GRID)]).config,
                          load_trials(TRIALS)[0])  # fmt: skip
    (results / f"{experiment_id(missing)}.json").unlink()
    error = refused(results, out, notice)
    assert set(error.refused) == {NAMES[2], NAMES[5]}
    assert all(f"{experiment_id(missing)}.json" in why for why in error.refused.values())
    assert [p.stem for p in error.made] == [NAMES[n] for n in (0, 1, 3, 4)]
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


def test_answers_without_scores_are_not_averaged_over(results, notice, tmp_path):
    kept = next(results.glob("scores/*.json")).name.removesuffix(".tune.scores.json")
    scores_file(results, setup=kept, missing=2)
    error = refused(results, tmp_path / "out", notice)
    assert "48 of 50" in error.refused[NAMES[3]]


def test_scores_of_several_setups_need_one_to_be_named(results, notice, tmp_path, drawn):
    scores_file(results, setup=LONGEST)
    scores_file(results, setup="fixed-bm25")
    error = refused(results, tmp_path / "out", notice)
    assert "--setup" in error.refused[NAMES[3]] and "fixed-bm25" in error.refused[NAMES[3]]
    make_all(results, tmp_path / "out", notice=notice, setup=LONGEST)
    assert LONGEST in words(drawn, NAMES[3]).replace("- ", "-")


def test_held_out_numbers_are_never_drawn(results, notice, tmp_path):
    before = [p.read_bytes() for p in make_all(results, tmp_path / "one", notice=notice)]
    setup = load_grid(GRID)[0]
    save(results, result(setup, half="held_out"), name=f"{experiment_id(setup)}.held_out-1")
    scores_file(results, setup=BEST, asked="held_out")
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
    (root / "run-001" / "performance.json").rename(root / "performance.json")
    assert len(make_all(root, tmp_path / "out", notice=notice)) == 6
    write_results(root / "run-002")
    (root / "run-002" / "performance.json").unlink()
    for path in (root / "run-002" / "scores").iterdir():
        path.unlink()
    with pytest.raises(ValueError, match="run-001.*run-002"):
        make_all(root, tmp_path / "out", notice=notice)
    assert len(make_all(root, tmp_path / "out", notice=notice, run="run-002")) == 6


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
    setup = "fixed-bm25"
    answer = script("answer_questions")
    assert answer.main([str(GRID), setup, *where, "-l", str(folders.labels),
                        "-o", str(results / "answers"), "--fake"]) == 0  # fmt: skip
    [saved] = (results / "answers").glob("*.json")
    assert load_answers(saved).setup == setup
    assert script("judge_answers").main(
        [str(saved), *where, "-o", str(results / "scores"), "--fake"]
    ) == 0  # fmt: skip
    measure = script("measure_performance")
    measure.main([str(GRID), setup, *where, "--runs", str(results / f"{setup}.json"),
                  str(tmp_path / "second" / f"{setup}.json"),
                  "-o", str(results / "performance.json"), "--fake"])  # fmt: skip
    assert len(make_all(results, tmp_path / "out", notice=notice, trials=weights)) == 6
    for name in NAMES:
        assert "STAND-IN" in words(drawn, name), name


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


def test_times_without_every_part_are_refused(results, notice, tmp_path):
    performance_file(results, load_grid(GRID)[0], seconds_per_question={})
    error = refused(results, tmp_path / "out", notice)
    assert list(error.refused) == [NAMES[4]] and "total" in error.refused[NAMES[4]]
