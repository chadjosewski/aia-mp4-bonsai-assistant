import importlib.util
import json
import re
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from mp4 import experiment, inputs
from mp4 import heldout as held_out_module
from mp4.base import BaseLLM
from mp4.config import load_settings
from mp4.embedding import HashEmbedder
from mp4.experiment import (
    ExperimentResult,
    OutsidePool,
    ResultMismatch,
    best,
    experiment_id,
    load_grid,
    load_result,
    run,
    run_grid,
)
from mp4.heldout import HeldOutUsed, heldout
from mp4.inputs import Inputs, LabelsUnusable
from mp4.questions import BroadQuestion, KeyPoint, SingleFact, SingleFacts
from mp4.registry import with_stand_ins
from mp4.relevance import STAND_IN
from mp4.repeats import compare_repeats
from mp4.schemas import Chunk, RetrievalResult, stable_id

ROOT = Path(__file__).parents[1]
GRID = ROOT / "config" / "experiments" / "grid.yaml"
BASE = load_settings(ROOT / "config" / "baseline.yaml")
KINDS = ["fixed", "recursive", "semantic"]
MINILM, MPNET = "all-MiniLM-L6-v2", "all-mpnet-base-v2"
TEXTS = [
    "A roof needs a label of its own before it is drawn.",
    "A door swings to the side that its type sets.",
    "Stairs take their height from the two levels they join.",
    "Pipes are cut where they cross a wall in the plan.",
    "Beams rest on columns and carry the slab above them.",
    "Windows sit in an opening that moves with them.",
]


# A copy from a ZIP has no history, and a computer may have no git.
needs_git = pytest.mark.skipif(
    not (ROOT / ".git").exists() or shutil.which("git") is None, reason="not a git checkout"
)


# --- The grid file


def test_the_grid_file_is_fifteen_distinct_setups_with_ids_of_their_own():
    grid = load_grid(GRID)
    assert len(grid) == 15 and len({s.model_dump_json() for s in grid}) == 15
    assert len({experiment_id(s) for s in grid}) == 15
    found = {(s.chunker.kind, s.retriever.kind, s.embedder.model) for s in grid}
    assert found == {
        *((c, r, e) for c in KINDS for r in ("dense", "hybrid") for e in (MINILM, MPNET)),
        *((c, "bm25", MINILM) for c in KINDS),
    }
    # All else is as in the base file.
    alike = {s.changed(chunker={"kind": "fixed"}, retriever={"kind": "dense"},
                       embedder={"model": MINILM}).model_dump_json() for s in grid}  # fmt: skip
    assert alike == {BASE.model_dump_json()}


def grid_file(folder: Path, **vary) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "base.yaml").write_text(json.dumps(BASE.model_dump()), encoding="utf-8")
    path = folder / "grid.yaml"
    keys = {k.replace("__", "."): v for k, v in vary.items()}
    path.write_text(json.dumps({"base": "base.yaml", "vary": keys}), encoding="utf-8")
    return path


def test_a_value_that_a_setup_does_not_use_makes_no_other_setup(tmp_path):
    path = grid_file(
        tmp_path, retriever__kind=["bm25", "dense", "hybrid"], retriever__alpha=[0.3, 0.7]
    )
    assert [experiment_id(s) for s in load_grid(path)] == [
        "fixed-bm25", f"fixed-dense-{MINILM}", f"fixed-hybrid-a0.3-{MINILM}",
        f"fixed-hybrid-a0.7-{MINILM}",
    ]  # fmt: skip


def test_a_pool_without_a_reranker_makes_no_other_setup(tmp_path):
    path = grid_file(tmp_path, reranker__model=[None, "m"], reranker__pool=[20, 30])
    assert [experiment_id(s) for s in load_grid(path)] == [
        f"fixed-dense-{MINILM}", f"fixed-dense-{MINILM}-top20-m", f"fixed-dense-{MINILM}-top30-m",
    ]  # fmt: skip


def test_an_id_names_the_reranker_and_fits_a_file_name():
    reranked = BASE.changed(reranker={"model": "BAAI/bge:base", "pool": 30})
    assert experiment_id(reranked) == f"fixed-dense-{MINILM}-top30-bge_base"


@pytest.mark.parametrize(
    ("vary", "message"),
    [
        ({"retriever__kindd": ["bm25"]}, "kindd"),
        ({"retreiver__kind": ["bm25"]}, "retreiver"),
        ({"top_k": [5]}, "top_k"),
        ({"chunker__size": [100, 200]}, "saved as"),
    ],
)
def test_a_grid_with_a_mistake_is_refused(tmp_path, vary, message):
    with pytest.raises(ValueError, match=message):
        load_grid(grid_file(tmp_path, **vary))


# --- One setup, with a search that is made up


def chunk(n: int) -> Chunk:
    text = TEXTS[n % len(TEXTS)]
    return Chunk(id=stable_id("c", n), content=text, metadata={"page_number": n + 1})


class Search:
    """Finds the passages listed for each question, and takes the time listed for each call."""

    reranker = None

    def __init__(self, answers: dict[str, list[int]], clock=None, takes=()):
        self.settings, self.answers, self.asked = BASE, answers, []
        self.chunks = [chunk(n) for n in range(6)]
        self.retriever, self.clock, self.takes = self, clock, list(takes)

    def retrieve(self, query, top_k=None):
        self.asked.append((query, top_k))
        if self.takes:
            self.clock.now += self.takes.pop(0)
        return [
            RetrievalResult(chunk=chunk(n), score=1.0, retriever_type="dense")
            for n in self.answers[query]
        ]


def question(ident: str, half: str = "tune", quotes=()) -> BroadQuestion:
    points = [KeyPoint(text="A point.", section_id=f"s{q[:3]}", quote=q) for q in quotes]
    return BroadQuestion(
        id=ident, question=f"About {ident}?", answer="This.", key_points=points, half=half
    )


ASKED = [question("a"), question("b")]
LABELS = {"a": {chunk(0).id, chunk(1).id}, "b": {chunk(5).id}}
JUDGED = {"a": {chunk(n).id for n in range(6)}, "b": {chunk(n).id for n in range(6)}}
ANSWERS = {"About a?": [0, 2, 1], "About b?": [0, 1, 2, 3, 4, 5]}


def test_metrics_are_means_over_the_questions_with_the_rank_of_a_hit_past_the_fifth_place():
    result = run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=Search(ANSWERS))
    assert result.metrics == pytest.approx(
        {
            "recall@5": 0.5,
            "precision@5": 0.2,
            "mrr": (1 + 1 / 6) / 2,
            "ndcg@5": 0.9197 / 2,  # (1 + 1/2) / (1 + 1/log2(3)), and 0
        },
        abs=5e-5,
    )
    first = result.query_results[0]
    assert (first.id, first.relevant) == ("a", 2)
    assert [(r.page, r.relevant) for r in first.retrieved] == [(1, True), (3, False), (2, True)]


def test_time_is_measured_after_one_warm_up_query(monkeypatch):
    class Clock:
        now = 0.0

        def perf_counter(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(experiment, "time", clock)
    asked = [question(str(i)) for i in range(5)]
    search = Search(
        {q.question: [0] for q in asked}, clock, [9.0, 0.010, 0.030, 0.020, 0.050, 0.040]
    )
    none = {q.id: set() for q in asked}
    result = run(BASE, asked, none, "tune", judged=none, pipeline=search)
    assert len(search.asked) == 6 and {k for _, k in search.asked} == {10}
    assert result.latency_ms == pytest.approx({"median": 30, "p95": 48})
    assert result.machine["device"] == "cpu" and result.machine["processor"]
    assert "node" not in result.machine


def test_each_model_is_recorded_with_its_device_and_revision(tmp_path, monkeypatch):
    class Model:
        device = "mps"
        transformers_model = SimpleNamespace(name_or_path=f"sentence-transformers/{MINILM}")

    # As the hub's own library keeps a model that it downloaded.
    kept, commit = tmp_path / f"models--sentence-transformers--{MINILM}", "0a" * 20
    for path, text in ((f"snapshots/{commit}/config.json", "{}"), ("refs/main", commit)):
        (kept / path).parent.mkdir(parents=True)
        (kept / path).write_text(text, encoding="utf-8")
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(tmp_path))

    search = Search(ANSWERS)
    search.embedder = SimpleNamespace(model=Model())
    folder = SimpleNamespace(name_or_path=str(tmp_path / "a folder"))  # not from the hub
    search.reranker = SimpleNamespace(
        model=SimpleNamespace(device="cpu", transformers_model=folder)
    )
    search.settings = BASE.changed(reranker={"model": "some-reranker"})
    made = run(search.settings, ASKED, LABELS, "tune", judged=JUDGED, pipeline=search)
    assert {role: m.model_dump() for role, m in made.models.items()} == {
        "embedder": {"name": MINILM, "revision": commit, "device": "mps"},
        "reranker": {"name": "some-reranker", "revision": None, "device": "cpu"},
    }
    assert run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=Search(ANSWERS)).models == {}


def test_the_device_of_the_model_is_recorded():
    class Model:
        device = "mps"

    search = Search(ANSWERS)
    search.embedder = type("Embedder", (), {"model": Model()})()
    result = run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=search)
    assert result.machine["device"] == "mps"


def test_passages_that_were_never_labelled_are_counted_in_the_first_five_places():
    judged = {"a": JUDGED["a"], "b": {chunk(n).id for n in (0, 1, 3, 4, 5)}}
    answers = {"About a?": [0, 2, 1], "About b?": [0, 1, 2, 3, 4, 5, 6]}  # not 2, third, nor 6
    made = run(BASE, ASKED, LABELS, "tune", judged=judged, pipeline=Search(answers))
    assert [q.outside_pool for q in made.query_results] == [0, 1] and made.outside_pool == 1
    assert [r.labelled for r in made.query_results[1].retrieved] == [
        True, True, False, True, True, True, False,
    ]  # fmt: skip


@pytest.mark.parametrize("field", ["total", "question", "passage"])
def test_a_result_that_does_not_count_unlabelled_passages_does_not_load(tmp_path, field):
    made = run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=Search(ANSWERS))
    data = made.model_dump(mode="json")
    part, name = {
        "total": (data, "outside_pool"),
        "question": (data["query_results"][0], "outside_pool"),
        "passage": (data["query_results"][0]["retrieved"][0], "labelled"),
    }[field]
    del part[name]
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        load_result(path)


FACTS = [
    SingleFact(question="Which door?", answer="x", quote="swings to the side", section_ids=["s"]),
    SingleFact(question="Which gap?", answer="x", quote="split over passages", section_ids=["s"]),
]


def test_single_facts_have_figures_of_their_own_and_change_no_other():
    search = Search({**ANSWERS, "Which door?": [3, 1], "Which gap?": [0]})
    alone = run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=search)
    both = run(BASE, ASKED, LABELS, "tune", judged=JUDGED, pipeline=search, single_facts=FACTS)
    assert alone.single_facts is None and both.metrics == alone.metrics
    assert [q.id for q in both.query_results] == ["a", "b"]
    # The second fact is whole in no passage: it counts as a miss and is not left out.
    assert both.single_facts.metrics == {"recall@5": 0.5, "mrr": 0.25}
    assert both.single_facts.without_passage == 1
    # These have no pool, so nothing is said about one.
    fact = both.single_facts.query_results[0].model_dump()
    assert "outside_pool" not in fact and "labelled" not in fact["retrieved"][0]


def test_a_run_refuses_what_does_not_belong_together():
    for change, message in (
        ({"questions": [question("a", "held_out")]}, "not of the tune half"),
        ({"labels": {"a": set()}}, "no labels for b"),
        ({"judged": {"b": set()}}, "no labels for a"),
        ({"questions": []}, "no questions"),
        ({"settings": BASE.changed(retriever={"kind": "bm25"})}, "other settings"),
    ):
        given = {"settings": BASE, "questions": ASKED, "labels": LABELS, "half": "tune",
                 "judged": JUDGED, **change}  # fmt: skip
        with pytest.raises(ValueError, match=message):
            run(**given, pipeline=Search(ANSWERS))


# --- Choosing


def result(ident="x", ndcg=0.8, mrr=0.7, median=10.0, **changes) -> ExperimentResult:
    fields = {
        "experiment_id": ident,
        "half": "tune",
        "config": BASE,
        "metrics": {"ndcg@5": ndcg, "mrr": mrr, "recall@5": 0.9, "precision@5": 0.6},
        "latency_ms": {"median": median, "p95": 2 * median},
        "machine": {"device": "cpu"},
        "query_results": [],
        "outside_pool": 0,
        **changes,
    }
    return ExperimentResult(**fields)


@pytest.mark.parametrize(
    ("winner", "loser"),
    [
        (result("b", ndcg=0.81, mrr=0.1, median=99), result("a")),
        (result("b", mrr=0.71, median=99), result("a")),
        (result("b", median=9), result("a")),
        (result("a"), result("b")),
        (result("b", ndcg=0.1 + 0.2, median=9), result("a", ndcg=0.3)),
        (result("b", ndcg=0.3, median=9), result("a", ndcg=0.1 + 0.2)),
    ],
)
def test_the_best_is_by_ndcg_then_mrr_then_time_then_id(winner, loser):
    assert best([winner, loser]) == best([loser, winner]) == winner


def test_the_best_is_never_chosen_from_held_out_results():
    with pytest.raises(ValueError, match="held-out"):
        best([result("a"), result("b", half="held_out")])
    with pytest.raises(ValueError, match="no results"):
        best([])


# --- The same setup twice


def saved(path: Path, made: ExperimentResult) -> Path:
    path.write_text(made.model_dump_json(), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("second", "passed", "failing"),
    [
        ({"ndcg": 0.84, "mrr": 0.67}, True, []),  # 5.0% up and 4.3% down
        ({"ndcg": 0.76, "median": 99}, True, []),  # 5.0% down, and time does not count
        ({"ndcg": 0.841}, False, ["ndcg@5"]),
        ({"mrr": 0.664}, False, ["mrr"]),  # 5.1% down
    ],
)
def test_repeats_must_be_within_five_percent_in_every_metric(tmp_path, second, passed, failing):
    one, two = saved(tmp_path / "1.json", result()), saved(tmp_path / "2.json", result(**second))
    repeat = compare_repeats(one, two)
    assert repeat.passed is passed
    assert [c.metric for c in repeat.changes if not c.passed] == failing
    assert len(repeat.changes) == 4


def test_a_metric_that_was_zero_may_only_stay_zero(tmp_path):
    one = saved(tmp_path / "1.json", result(mrr=0.0))
    assert compare_repeats(one, one).passed
    assert not compare_repeats(one, saved(tmp_path / "2.json", result(mrr=0.001))).passed


def facts(recall=0.5, **metrics):
    metrics = {"recall@5": recall, "mrr": 0.4, **metrics}
    return {
        "metrics": {k: v for k, v in metrics.items() if v is not None},
        "without_passage": 0,
        "query_results": [],
    }


def test_repeats_compare_the_single_facts_too(tmp_path):
    one = saved(tmp_path / "1.json", result(single_facts=facts(0.5)))
    two = saved(tmp_path / "2.json", result(single_facts=facts(0.6)))
    failing = [c for c in compare_repeats(one, two).changes if not c.passed]
    assert [c.metric for c in failing] == ["single facts recall@5"]
    assert failing[0].relative == pytest.approx(0.2)


FOUR = {"ndcg@5": 0.8, "mrr": 0.7, "recall@5": 0.9, "precision@5": 0.6}
THREE = {k: v for k, v in FOUR.items() if k != "mrr"}


@pytest.mark.parametrize(
    ("one", "two", "message"),
    [
        ({"metrics": THREE}, {}, r"1\.json has no mrr"),
        ({}, {"metrics": THREE}, r"2\.json has no mrr"),
        ({"metrics": THREE}, {"metrics": THREE}, r"1\.json has no mrr"),
        ({"metrics": {}}, {"metrics": {}}, r"no ndcg@5, mrr, recall@5, precision@5"),
        ({}, {"metrics": {**FOUR, "map": 0.5}}, r"2\.json has an unknown map"),
        ({"single_facts": facts()}, {}, r"2\.json has no single facts"),
        ({}, {"single_facts": facts()}, r"1\.json has no single facts"),
        (*[{"single_facts": facts(mrr=None)}] * 2, r"1\.json has no single facts mrr"),
        ({"single_facts": facts()}, {"single_facts": facts(None)}, r"2.*no single facts recall@5"),
    ],
)
def test_a_comparison_never_passes_over_what_is_missing(tmp_path, one, two, message):
    paths = saved(tmp_path / "1.json", result(**one)), saved(tmp_path / "2.json", result(**two))
    with pytest.raises(ValueError, match=message):
        compare_repeats(*paths)


def models(revision="a1", device="cuda:0", **others):
    made = {"embedder": {"name": MINILM, "revision": revision, "device": device}, **others}
    return {"models": made}


def test_repeats_with_another_revision_of_a_model_are_not_compared(tmp_path):
    one = saved(tmp_path / "1.json", result(**models()))
    assert compare_repeats(one, saved(tmp_path / "2.json", result(**models()))).passed
    for other, named in ((models("b2"), "b2"), (models(None), "unknown"), ({}, "unknown")):
        two = saved(tmp_path / "2.json", result(**other))
        with pytest.raises(ValueError, match=f"embedder.*{MINILM}.*a1.*{MINILM}.*{named}"):
            compare_repeats(one, two)


def test_repeats_on_another_device_are_compared_with_a_warning(tmp_path, caplog):
    one = saved(tmp_path / "1.json", result(**models()))
    assert compare_repeats(one, one).passed and not caplog.records
    assert compare_repeats(one, saved(tmp_path / "2.json", result(**models(device="cpu")))).passed
    [warning] = caplog.records
    assert warning.levelname == "WARNING"
    assert "cuda:0" in warning.message and "cpu" in warning.message


@pytest.mark.parametrize(
    "other", [{"ident": "y"}, {"half": "held_out"}, {"made_from": {"labels": "1"}}]
)
def test_results_of_different_setups_are_not_repeats(tmp_path, other):
    one, two = saved(tmp_path / "1.json", result()), saved(tmp_path / "2.json", result(**other))
    with pytest.raises(ValueError, match="same setup"):
        compare_repeats(one, two)


# --- The grid, over small PDFs


def script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Judge(BaseLLM):
    """Calls the first `count` passages relevant."""

    def __init__(self, count: int):
        self.count = count

    def structured(self, prompt, system_prompt, response_model):
        asked = int(re.search(r"passage, 1 to (\d+)\.", prompt)[1])
        return response_model.model_validate(
            {"verdicts": [{"passage": n, "relevant": n <= self.count} for n in range(1, asked + 1)]}
        )


class Folders:
    """Invented PDFs, questions of both halves, and their labels."""

    def __init__(self, root: Path):
        self.root = root
        self.papers, self.questions, self.labels = (
            root / name for name in ("papers", "questions", "labels")
        )
        self.papers.mkdir()
        for i in range(3):
            self.write_pdf(f"{i}.pdf", TEXTS[2 * i : 2 * i + 2])
        self.write_questions("tune")
        self.write_questions("held_out")

    def write_pdf(self, name: str, texts: list[str]) -> None:
        with pymupdf.open() as pdf:
            for text in texts:
                lines = [text, *(f"Line {n} of {text[:12]} is filler." for n in range(30))]
                pdf.new_page().insert_text((50, 60), "\n".join(lines), fontsize=9)
            pdf.save(self.papers / name)

    def write_questions(self, half: str, count: int = 3) -> None:
        self.questions.mkdir(exist_ok=True)
        quotes = ("A roof needs a label of its own", "swings to the side that its type sets")
        made = [question(f"{half}-{i}", half, quotes) for i in range(count)]
        path = self.questions / f"{half}.json"
        path.write_text(json.dumps([q.model_dump() for q in made]), encoding="utf-8")

    def label(self, monkeypatch, half="tune", relevant=3, *, paid=False) -> None:
        module = script("make_labels")
        monkeypatch.setattr(module, "_StandIn", lambda: Judge(relevant))
        monkeypatch.setattr(module, "OpenAILLM", lambda settings, meter: Judge(relevant))
        monkeypatch.setattr(module, "STEmbedder", lambda name: HashEmbedder())
        monkeypatch.setattr(module, "CACHE", self.root / "cache")
        module.main([str(self.papers), "-q", str(self.questions), "-o", str(self.labels),
                     "--half", half, "--paid" if paid else "--fake"])  # fmt: skip

    def inputs(self, **options) -> Inputs:
        return Inputs(self.papers, self.questions, self.labels, **{"stand_in": True, **options})


@pytest.fixture
def folders(tmp_path, monkeypatch):
    made = Folders(tmp_path)
    made.label(monkeypatch)
    return made


@pytest.fixture
def offline_models(monkeypatch):
    """With these the real chunkers and settings run without a tokenizer or a model."""
    monkeypatch.setattr("mp4.chunking.count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr("mp4.registry.STEmbedder", lambda name: HashEmbedder())


def stand_ins():
    return with_stand_ins(load_grid(GRID))


@pytest.fixture
def no_building(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("did work that should have been refused or skipped")

    def forbid():
        for name in ("load_pdf", "build_embedder", "build_stand_in_chunker", "Pipeline"):
            monkeypatch.setattr(inputs, name, refuse)
        monkeypatch.setattr(experiment, "run", refuse)

    return forbid


def test_the_grid_saves_each_setup_with_its_configuration_and_every_question(folders, tmp_path):
    grid, out = stand_ins(), tmp_path / "out"
    results = run_grid(grid, inputs=folders.inputs(single_facts=FACTS[:1]), out=out)
    assert [r.config for r in results] == grid
    assert {p.name for p in out.iterdir()} == {f"{experiment_id(s)}.json" for s in grid}
    for setup, made in zip(grid, results, strict=True):
        path = out / f"{experiment_id(setup)}.json"
        assert load_result(path) == made
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["config"] == setup.model_dump() and data["half"] == "tune"
        assert [q["id"] for q in data["query_results"]] == ["tune-0", "tune-1", "tune-2"]
        assert set(data["made_from"]) >= {"settings", "labels", "questions", "index"}
        assert data["single_facts"]["metrics"]["recall@5"] > 0
        assert data["outside_pool"] == 0  # the labels were made from these very setups


def test_a_saved_result_holds_no_text_of_the_book_or_the_questions(folders, tmp_path):
    out = tmp_path / "out"
    run_grid(stand_ins()[:3], inputs=folders.inputs(single_facts=FACTS), out=out)
    written = "".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    for text in ("roof", "door", "filler", "About", "Which", ".pdf"):
        assert text not in written
    found = json.loads(written.split("\n}\n")[0] + "}")["query_results"][0]["retrieved"][0]
    assert set(found) == {"chunk_id", "page", "relevant", "labelled"}


def test_a_second_run_reads_what_is_saved_and_does_no_work(folders, tmp_path, no_building):
    grid, out = stand_ins(), tmp_path / "out"
    first = run_grid(grid, inputs=folders.inputs(), out=out)
    times = {p: p.stat().st_mtime_ns for p in out.iterdir()}
    no_building()
    assert run_grid(grid, inputs=folders.inputs(), out=out) == first
    assert {p: p.stat().st_mtime_ns for p in out.iterdir()} == times


def test_a_run_that_stopped_goes_on_with_the_next_setup(folders, tmp_path, monkeypatch):
    grid, out, real, ran = stand_ins()[:4], tmp_path / "out", experiment.run, []

    def stops(settings, *args, **kwargs):
        if len(ran) == 2:
            raise KeyboardInterrupt
        ran.append(settings)
        return real(settings, *args, **kwargs)

    monkeypatch.setattr(experiment, "run", stops)
    with pytest.raises(KeyboardInterrupt):
        run_grid(grid, inputs=folders.inputs(), out=out)
    ran.clear()
    assert len(run_grid(grid, inputs=folders.inputs(), out=out)) == 4 and ran == grid[2:]


def test_a_changed_input_is_refused_by_name_before_any_work(
    folders, tmp_path, monkeypatch, no_building
):
    grid, out = stand_ins(), tmp_path / "out"
    run_grid(grid[:1], inputs=folders.inputs(), out=out)

    llm = [grid[0].changed(llm={"model": "another"})]
    with pytest.raises(ResultMismatch, match="other settings:"):
        run_grid(llm, inputs=folders.inputs(), out=out)
    with pytest.raises(ResultMismatch, match="other single facts:"):
        run_grid(grid, inputs=folders.inputs(single_facts=FACTS), out=out)

    (folders.labels / "fixed" / "tune.json").unlink()
    folders.label(monkeypatch, relevant=2)
    no_building()
    with pytest.raises(ResultMismatch, match="other labels:"):
        run_grid(grid, inputs=folders.inputs(), out=out)


def test_results_scored_with_other_labels_are_never_mixed_in_a_folder(
    folders, tmp_path, monkeypatch, no_building
):
    grid, out = stand_ins(), tmp_path / "out"
    run_grid([grid[0], grid[5]], inputs=folders.inputs(), out=out)  # a fixed and a recursive one
    (out / "notes.json").write_text("[]", encoding="utf-8")  # no result, so of no concern
    (folders.labels / "fixed" / "tune.json").unlink()
    folders.label(monkeypatch, relevant=2)
    run_grid([grid[6]], inputs=folders.inputs(), out=out)  # those labels are as they were
    no_building()
    with pytest.raises(ResultMismatch, match="other labels.*fixed-bm25.*every setup.*new folder"):
        run_grid([grid[1]], inputs=folders.inputs(), out=out)


def test_a_grid_with_rerankers_runs_without_models(folders, tmp_path):
    path = grid_file(tmp_path / "g", reranker__model=[None, "org/one", "two", "gpt-5.4-mini"])
    made = run_grid(with_stand_ins(load_grid(path)), inputs=folders.inputs(), out=tmp_path / "o")
    orders = [[r.chunk_id for r in m.query_results[0].retrieved] for m in made]
    assert len(made) == 4 and all(a != b for i, a in enumerate(orders) for b in orders[:i])


def test_a_reranker_is_loaded_once_for_all_its_setups(folders, monkeypatch):
    built = []
    monkeypatch.setattr(inputs, "build_reranker", lambda s, *a: built.append(s) or object())
    shared = folders.inputs()
    judged = shared.labels([BASE], "tune", shared.questions("tune"))["fixed"]
    for kind in ("bm25", "dense"):
        setup = BASE.changed(embedder={"model": "hash-bow-256"}, retriever={"kind": kind},
                             reranker={"model": "hash-rerank-a"})  # fmt: skip
        shared.pipeline(setup, judged)
    assert len(built) == 1


def test_other_pdfs_or_questions_change_what_a_result_was_made_from(folders, tmp_path, monkeypatch):
    grid, out = stand_ins()[:1], tmp_path / "out"
    run_grid(grid, inputs=folders.inputs(), out=out)
    folders.write_pdf("more.pdf", ["A chapter that is new."])
    folders.write_questions("tune", 2)
    for kind in KINDS:
        (folders.labels / kind / "tune.json").unlink()
    folders.label(monkeypatch)
    with pytest.raises(ResultMismatch, match="other questions and labels and index:"):
        run_grid(grid, inputs=folders.inputs(), out=out)


# --- Labels that must not be used


def refusal(folders, tmp_path, **options) -> str:
    with pytest.raises(LabelsUnusable) as error:
        run_grid(stand_ins(), inputs=folders.inputs(**options), out=tmp_path / "out")
    assert not (tmp_path / "out").exists()
    return str(error.value)


def test_missing_and_incomplete_labels_are_each_named(folders, tmp_path, no_building):
    (folders.labels / "recursive" / "tune.json").unlink()
    path = folders.labels / "semantic" / "tune.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8"))[1:]), encoding="utf-8")
    no_building()
    message = refusal(folders, tmp_path)
    assert re.search(r"recursive, .*there are none", message)
    assert re.search(r"semantic, .*incomplete.* tune-0", message)
    assert "fixed" not in message


@pytest.mark.parametrize("change", ["added", "removed", "other bytes"])
def test_labels_from_other_pdfs_are_refused(folders, tmp_path, no_building, change):
    if change == "added":  # no labelled passage is missing then, but none of the new ones was seen
        folders.write_pdf("more.pdf", ["A chapter that is new."])
    elif change == "removed":
        (folders.papers / "2.pdf").unlink()
    else:
        folders.write_pdf("2.pdf", ["Rewritten."])
    no_building()
    message = refusal(folders, tmp_path)
    assert all(re.search(f"{kind}, .*other PDFs", message) for kind in KINDS)


def test_a_renamed_or_repeated_pdf_is_the_same_pdf(folders, tmp_path):
    (folders.papers / "2.pdf").rename(folders.papers / "z.pdf")
    (folders.papers / "copy.pdf").write_bytes((folders.papers / "0.pdf").read_bytes())
    assert len(run_grid(stand_ins()[:1], inputs=folders.inputs(), out=tmp_path / "out")) == 1


def test_labels_that_miss_the_ceiling_are_refused(folders, tmp_path, monkeypatch, no_building):
    (folders.labels / "fixed" / "tune.json").unlink()
    folders.label(monkeypatch, relevant=0)  # two relevant passages: Precision@5 cannot pass 0.4
    no_building()
    message = refusal(folders, tmp_path)
    assert re.search(r"fixed, .*miss the ceiling.*Precision@5 0\.400", message)
    assert "recursive" not in message


def test_labels_for_another_question_of_the_same_id_are_refused(folders, tmp_path):
    path = folders.questions / "tune.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("About tune-1?", "Something else?"), encoding="utf-8")
    assert re.search("fixed, .*another wording of tune-1 ", refusal(folders, tmp_path))
    folders.write_questions("tune", 2)
    assert re.search("fixed, .*other questions.* tune-2", refusal(folders, tmp_path))


def test_labels_for_other_passages_of_the_same_pdfs_are_refused(folders, tmp_path):
    smaller = [s.changed(chunker={"size": 60}) for s in stand_ins()[:1]]
    with pytest.raises(LabelsUnusable, match="fixed: .*other passages"):
        run_grid(smaller, inputs=folders.inputs(), out=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_stand_in_labels_do_not_serve_a_real_run(folders, tmp_path, no_building):
    no_building()
    with pytest.raises(LabelsUnusable, match="without a model"):
        run_grid(load_grid(GRID), inputs=folders.inputs(stand_in=False), out=tmp_path / "out")


# --- What a setup costs


HOSTED = {"model": "gpt-5.4-mini"}


def test_a_hosted_reranker_needs_leave_to_be_paid_for(folders, tmp_path, no_building):
    no_building()
    grid = [BASE, BASE.changed(reranker=HOSTED)]
    with pytest.raises(ValueError, match=r"gpt-5\.4-mini.*--paid"):
        run_grid(grid, inputs=folders.inputs(stand_in=False), out=tmp_path / "out")
    folders.inputs(stand_in=False, paid=True).refuse_unrunnable(grid)


def test_a_run_without_models_names_none(folders):
    for setup in (BASE, BASE.changed(embedder={"model": "hash-bow-256"}, reranker={"model": "m"})):
        with pytest.raises(ValueError, match="stand-in|without models"):
            folders.inputs().refuse_unrunnable([setup])


# --- The held-out half


@pytest.fixture
def ready(tmp_path, monkeypatch, offline_models):
    """Labels of both halves as a real run would have them, and an empty list of held-out runs."""
    made = Folders(tmp_path)
    made.label(monkeypatch, paid=True)
    made.label(monkeypatch, "held_out", paid=True)
    made.guard, made.out = tmp_path / "runs.json", tmp_path / "out"
    made.guard.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(held_out_module, "current_commit", lambda: "c0ffee")
    return made


def score_held_out(ready, *args, settings=BASE, **options):
    inputs = ready.inputs(stand_in=False)
    return heldout(settings, *args, inputs=inputs, guard=ready.guard, out=ready.out, **options)


def runs(ready) -> list[dict]:
    return json.loads(ready.guard.read_text(encoding="utf-8"))


def test_the_held_out_half_is_scored_once(ready):
    made = score_held_out(ready)
    assert made.half == "held_out"
    assert [q.id for q in made.query_results] == ["held_out-0", "held_out-1", "held_out-2"]
    assert made.outside_pool == 0 and made.query_results[0].retrieved[0].labelled
    [entry] = runs(ready)
    assert entry["setup"] == experiment_id(BASE) and entry["commit"] == "c0ffee"
    assert re.match(r"\d{4}-\d\d-\d\dT", entry["date"])
    assert entry["settings"] == made.made_from["settings"] and entry["answers"] == []
    # Neither another setup nor an empty results folder makes it a first run again.
    for path in ready.out.iterdir():
        path.unlink()
    for settings in (BASE, BASE.changed(retriever={"kind": "bm25"})):
        with pytest.raises(HeldOutUsed, match="c0ffee"):
            score_held_out(ready, settings=settings)
    assert runs(ready) == [entry]


def test_a_forced_repeat_is_recorded_with_its_reason_and_keeps_the_first_result(ready):
    score_held_out(ready)
    for reason in (None, "  "):
        with pytest.raises(ValueError, match="reason"):
            score_held_out(ready, force=True, reason=reason)
    score_held_out(ready, force=True, reason="The first index was damaged.")
    assert [r["forced_because"] for r in runs(ready)] == [None, "The first index was damaged."]
    assert len(list(ready.out.iterdir())) == 2


@pytest.mark.parametrize("forced", [False, True])
def test_of_two_held_out_runs_started_together_one_goes_ahead(ready, monkeypatch, forced):
    if forced:
        score_held_out(ready)
    both_ready = threading.Barrier(2)  # each has read the list, and neither has written to it
    build, save, ended = Inputs.pipeline, held_out_module.save_json, []

    def built(*args):
        made = build(*args)
        both_ready.wait(timeout=30)
        return made

    def slowly(path, data):
        time.sleep(0.2)  # long enough for the other to get in, if nothing keeps it out
        save(path, data)

    def score():
        try:
            ended.append(score_held_out(ready, force=forced, reason="Why." if forced else None))
        except HeldOutUsed as error:
            ended.append(error)

    before = runs(ready)
    monkeypatch.setattr(Inputs, "pipeline", built)
    monkeypatch.setattr(held_out_module, "save_json", slowly)
    threads = [threading.Thread(target=score) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    [refused] = [e for e in ended if isinstance(e, HeldOutUsed)]
    assert "while this one" in str(refused) and len(ended) == 2
    assert runs(ready)[:-1] == before and len(runs(ready)) == len(before) + 1


def test_a_run_that_breaks_off_while_asking_counts(ready, monkeypatch):
    def breaks(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(held_out_module, "run", breaks)
    with pytest.raises(RuntimeError):
        score_held_out(ready)
    assert len(runs(ready)) == 1


def test_a_run_that_is_refused_does_not_count(ready):
    (ready.labels / "fixed" / "held_out.json").unlink()
    with pytest.raises(LabelsUnusable, match="fixed, held_out half: there are none"):
        score_held_out(ready)
    with pytest.raises(ValueError, match="--paid"):
        score_held_out(ready, settings=BASE.changed(reranker=HOSTED))
    assert runs(ready) == []


def unlabel(ready) -> int:
    """Take the verdict from what the setup finds first, for two questions. How many that is."""
    path = ready.labels / "fixed" / "held_out.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    inputs = ready.inputs(stand_in=False)
    questions = inputs.questions("held_out")
    judged = inputs.labels([BASE], "held_out", questions)["fixed"]
    found = inputs.pipeline(BASE, judged).retrieve(questions[0].question, 10)
    for labels, places in ((data[0], (4, 8)), (data[1], (0, 1))):  # MRR reads all 10 places
        gone = {str(found[n].chunk.id) for n in places}
        labels["judgements"] = [j for j in labels["judgements"] if j["chunk_id"] not in gone]
    path.write_text(json.dumps(data), encoding="utf-8")
    return 4


def test_a_held_out_run_with_passages_outside_the_pool_is_refused_and_does_not_count(
    ready, evaluate, capsys
):
    outside, before = unlabel(ready), ready.guard.read_bytes()
    assert evaluate.main(argv(ready, ready.out, "--held-out", experiment_id(BASE))) == 1
    printed, error = capsys.readouterr()
    assert f"{outside} passages in its first 10 places" in error and "not recorded" in error
    assert not re.search("relevant|ndcg|mrr|recall|precision", printed + error, re.IGNORECASE)
    assert ready.guard.read_bytes() == before and not ready.out.exists()


@pytest.mark.parametrize("reviewed", [False, True])
def test_the_command_that_is_told_adds_to_the_labels_in_the_way_they_were_made(
    ready, monkeypatch, reviewed
):
    unlabel(ready)
    path = ready.labels / "fixed" / "held_out.json"
    if reviewed:
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"server": "OpenAI"', '"server": "reviewed"'), "utf-8")
    with pytest.raises(OutsidePool) as told:
        score_held_out(ready)
    make_labels, given = script("make_labels"), []
    monkeypatch.setattr(make_labels, "_extend", lambda args: given.append(args) or 0)
    commands = re.findall(r"scripts/make_labels.py (.*?)(?=[,.] |\.?$)", str(told.value))
    for command in commands:
        assert make_labels.main(command.split()) == 0  # with all that the script asks for
    assert {(a.setup, a.half, a.reason) for a in given} == {
        (experiment_id(BASE), "held_out", "TEXT")
    }
    modes = [(a.paid, bool(a.to_review), bool(a.reviewed)) for a in given]
    assert modes == ([(False, True, False), (False, False, True)] if reviewed
                     else [(True, False, False)])  # fmt: skip


def test_an_output_folder_that_cannot_be_made_does_not_use_up_the_half(ready, evaluate, capsys):
    ready.out.write_text("A file, and not a folder.", encoding="utf-8")
    assert evaluate.main(argv(ready, ready.out, "--held-out", experiment_id(BASE))) == 1
    error = capsys.readouterr().err  # Windows doubles the backslashes of the path in it
    assert ready.out.name in error and "not recorded" in error and runs(ready) == []


def test_a_forced_repeat_is_refused_for_the_same_reason(ready):
    score_held_out(ready)
    unlabel(ready)
    with pytest.raises(OutsidePool):
        score_held_out(ready, force=True, reason="Why.")
    assert len(runs(ready)) == 1 and len(list(ready.out.iterdir())) == 1


def test_a_missing_list_of_runs_is_not_an_empty_one(ready):
    ready.guard.unlink()
    with pytest.raises(HeldOutUsed, match="restore it"):
        score_held_out(ready)


def test_a_result_that_the_list_does_not_have_is_refused(ready):
    score_held_out(ready)
    ready.guard.write_text("[]", encoding="utf-8")
    with pytest.raises(HeldOutUsed, match="does not list"):
        score_held_out(ready)


def test_the_ceiling_checked_for_a_held_out_run_is_the_tuning_one(ready, monkeypatch):
    path = ready.labels / "fixed" / "held_out.json"
    path.unlink()
    ready.label(monkeypatch, "held_out", relevant=0, paid=True)
    assert score_held_out(ready).half == "held_out"  # nothing about that half's labels is told
    for half in ("held_out", "tune"):
        (ready.labels / "fixed" / f"{half}.json").unlink()
        ready.label(monkeypatch, half, relevant=0, paid=True)
    with pytest.raises(LabelsUnusable, match="fixed, tune half: they miss the ceiling"):
        score_held_out(ready, force=True, reason="A test.")


def test_a_grid_is_not_run_on_the_held_out_half(ready):
    with pytest.raises(ValueError, match="only run on the tuning half"):
        run_grid([BASE], "held_out", inputs=ready.inputs(stand_in=False), out=ready.out)


def test_a_held_out_run_needs_real_models(ready):
    with pytest.raises(ValueError, match="without models"):
        heldout(BASE, inputs=ready.inputs(), guard=ready.guard, out=ready.out)


@needs_git
def test_the_commit_is_that_of_this_repository():
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", held_out_module.current_commit())


# --- The script


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    module = script("evaluate")
    monkeypatch.setattr(module, "GUARD", tmp_path / "runs.json")
    monkeypatch.setattr(module, "CACHE", tmp_path / "cache")
    return module


def argv(folders, out, *more) -> list[str]:
    return [str(GRID), "-p", str(folders.papers), "-q", str(folders.questions),
            "-l", str(folders.labels), "-o", str(out), *more]  # fmt: skip


def test_the_script_runs_the_grid_without_opening_the_held_out_half(
    folders, evaluate, tmp_path, capsys
):
    (folders.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    out = tmp_path / "out"
    assert evaluate.main(argv(folders, out, "--fake")) == 0
    printed = capsys.readouterr().out
    rows = re.findall(r"^((?:fixed|recursive|semantic)-\S+) +[\d.]+", printed, re.MULTILINE)
    assert len(rows) == len(set(rows)) == 15 and len(list(out.iterdir())) == 15
    assert f"MRR: {rows[0]}" in printed and "mean nothing" in printed
    assert not evaluate.GUARD.exists()


def test_the_script_prints_the_single_facts_in_a_table_of_their_own(
    folders, evaluate, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(evaluate, "_single_facts", lambda run, folder: FACTS)
    more = ("--fake", "--single-facts", "run", "--corpus", "corpus")
    assert evaluate.main(argv(folders, tmp_path / "out", *more)) == 0
    broad, facts = capsys.readouterr().out.split("Single-fact questions (2)")
    assert "Broad questions (3)" in broad and "NDCG@5" not in facts.split("Best by")[0]
    assert len(re.findall(r"^fixed-", facts, re.MULTILINE)) == 5


def test_twenty_single_facts_are_drawn_the_same_way_each_time(evaluate, monkeypatch):
    facts = [FACTS[0].model_copy(update={"question": f"Fact {n}?"}) for n in range(30)]
    corpus = type("Corpus", (), {"sections": [], "agent": {}, "author": {}})
    monkeypatch.setattr(evaluate, "read_corpus", lambda folder: corpus)
    monkeypatch.setattr(evaluate, "load_single_facts", lambda run, used: SingleFacts(facts, 30))
    drawn = evaluate._single_facts(Path("run"), Path("corpus"))
    assert len({f.question for f in drawn}) == 20
    assert evaluate._single_facts(Path("run"), Path("corpus")) == drawn
    del facts[19:]
    with pytest.raises(ValueError, match="only 19"):
        evaluate._single_facts(Path("run"), Path("corpus"))


def test_the_script_refuses_unusable_labels_in_a_few_lines(folders, evaluate, tmp_path, capsys):
    (folders.labels / "fixed" / "tune.json").unlink()
    assert evaluate.main(argv(folders, tmp_path / "out", "--fake")) == 1
    error = capsys.readouterr().err
    assert "fixed, tune half: there are none" in error and "Traceback" not in error


def test_the_script_scores_one_named_setup_on_the_held_out_half(ready, evaluate, capsys):
    name = experiment_id(BASE)
    assert evaluate.main(argv(ready, ready.out, "--held-out", "nothing")) == 1
    assert name in capsys.readouterr().err and runs(ready) == []
    assert evaluate.main(argv(ready, ready.out, "--held-out", name)) == 0
    assert evaluate.main(argv(ready, ready.out, "--held-out", name)) == 1
    assert "scored once" in capsys.readouterr().err
    assert evaluate.main(argv(ready, ready.out, "--held-out", name, "--force", "Why not.")) == 0
    assert [r["forced_because"] for r in runs(ready)] == [None, "Why not."]


@pytest.mark.parametrize("stop", [KeyboardInterrupt, RuntimeError("out of memory")])
def test_a_held_out_run_that_stops_says_that_it_was_used(
    ready, evaluate, monkeypatch, capsys, stop
):
    def stops(*args, **kwargs):
        raise stop

    name = experiment_id(BASE)
    with monkeypatch.context() as patch:
        patch.setattr(Inputs, "pipeline", stops)
        assert evaluate.main(argv(ready, ready.out, "--held-out", name)) in (1, 130)
    error = capsys.readouterr().err
    assert runs(ready) == [] and "--force" not in error and "not recorded" in error

    monkeypatch.setattr(held_out_module, "run", stops)
    assert evaluate.main(argv(ready, ready.out, "--held-out", name)) in (1, 130)
    error = capsys.readouterr().err
    assert len(runs(ready)) == 1 and "recorded as used" in error and "--force" in error
    assert "continues" not in error


def held_open(monkeypatch, path: Path, *, after: int = 0, times: int = 10**9) -> None:
    """As on Windows while another process has the file: reads fail once `after` have gone well."""
    monkeypatch.setattr("mp4.files.REPLACE_WAIT_S", 0.05)
    calls = []

    def guarded(real):
        def read(self, *args, **kwargs):
            if self == path:
                calls.append(self)
                if after < len(calls) <= after + times:
                    raise PermissionError(13, "Access is denied", str(self))
            return real(self, *args, **kwargs)

        return read

    for name in ("read_bytes", "read_text"):
        monkeypatch.setattr(Path, name, guarded(getattr(Path, name)))


def test_the_list_of_runs_is_read_again_while_another_process_holds_it(
    ready, evaluate, monkeypatch
):
    held_open(monkeypatch, ready.guard, times=2)
    assert evaluate.main(argv(ready, ready.out, "--held-out", experiment_id(BASE))) == 0
    assert len(runs(ready)) == 1


def test_a_list_of_runs_that_cannot_be_read_stops_the_run_in_plain_words(
    ready, evaluate, monkeypatch, capsys
):
    with monkeypatch.context() as patch:
        held_open(patch, ready.guard)
        assert evaluate.main(argv(ready, ready.out, "--held-out", experiment_id(BASE))) == 1
    error = capsys.readouterr().err
    assert "runs.json cannot be read" in error and "Access is denied" in error
    assert "held-out half is as it was" in error and runs(ready) == []


def test_a_stopped_run_does_not_guess_when_the_list_cannot_be_read(
    ready, evaluate, monkeypatch, capsys
):
    def stops(*args, **kwargs):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(held_out_module, "run", stops)
    with monkeypatch.context() as patch:
        held_open(patch, ready.guard, after=3)  # the script's read and the run's own two
        assert evaluate.main(argv(ready, ready.out, "--held-out", experiment_id(BASE))) == 1
    error = capsys.readouterr().err
    assert "out of memory" in error and "Look in it" in error and "not recorded" not in error
    assert len(runs(ready)) == 1


def test_a_stopped_grid_still_says_that_it_can_go_on(
    folders, evaluate, tmp_path, monkeypatch, capsys
):
    def stops(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(experiment, "run", stops)
    assert evaluate.main(argv(folders, tmp_path / "out", "--fake")) == 130
    assert "same command continues" in capsys.readouterr().err


def test_the_table_shows_the_passages_outside_the_pool(evaluate, capsys):
    evaluate._show([result(outside_pool=37, machine={"device": "cpu", "processor": "x"})])
    header, row = capsys.readouterr().out.splitlines()[-3:-1]
    assert "outside pool" in header and re.search(r"\b37\b", row)


@pytest.mark.parametrize(
    "flags",
    [
        ("--fake", "--held-out", "x"),
        ("--force", "why"),
        ("--fake", "--paid"),
        ("--single-facts", "run"),
    ],
)
def test_flags_that_do_not_go_together_are_refused(folders, evaluate, tmp_path, flags):
    with pytest.raises(SystemExit):
        evaluate.main(argv(folders, tmp_path / "out", *flags))


def test_single_facts_are_not_shown_as_a_result_of_the_held_out_half(ready, evaluate, capsys):
    more = ("--held-out", experiment_id(BASE), "--single-facts", "run", "--corpus", "corpus")
    with pytest.raises(SystemExit):
        evaluate.main(argv(ready, ready.out, *more))
    assert "every tuning run showed the same ones" in capsys.readouterr().err


def test_the_kept_list_of_held_out_runs_is_there_for_the_script():
    assert isinstance(json.loads(script("evaluate").GUARD.read_text(encoding="utf-8")), list)


def test_stand_in_labels_say_so(folders):
    judged = json.loads((folders.labels / "fixed" / "tune.json").read_text(encoding="utf-8"))
    assert {q["made_from"]["model"] for q in judged} == {STAND_IN}
