import json
import re
import shutil
from types import SimpleNamespace

import pytest
from test_answers import CHUNKS, GOOD, Search
from test_experiment import GRID, Folders, script

from mp4 import performance
from mp4.embedding import HashEmbedder
from mp4.experiment import load_grid, load_result, run_grid
from mp4.llm import BadReply, CapReached, FakeLLM, Refused
from mp4.performance import Spread, ask_all, gpu_peaks, index_bytes, process_peak
from mp4.pipeline import Pipeline
from mp4.registry import build_stand_in_chunker, with_stand_ins

NAME = "fixed-dense-hash-bow-256"
BAD = {"answer": "It is so [9].", "covered": True}


class Clock:
    now = 0.0

    def perf_counter(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    made = Clock()
    monkeypatch.setattr(performance, "time", made)
    return made


class SlowSearch(Search):
    def __init__(self, clock, takes):
        super().__init__()
        self.clock, self.takes = clock, list(takes)

    def retrieve(self, query, top_k=None):
        self.clock.now += self.takes.pop(0)
        return super().retrieve(query, top_k)


class SlowLLM(FakeLLM):
    def __init__(self, clock, replies, seconds):
        super().__init__(replies)
        self.clock, self.seconds = clock, seconds

    def structured(self, *args, **kwargs):
        self.clock.now += self.seconds
        return super().structured(*args, **kwargs)


def test_retrieval_and_answer_are_timed_apart_after_one_search_that_does_not_count(clock):
    search = SlowSearch(clock, [50.0, 0.1, 0.2, 0.6])
    timed = ask_all(["a?", "b?", "c?"], search, SlowLLM(clock, [GOOD, BAD, GOOD, GOOD], 2.0))
    assert timed.retrieval == pytest.approx([0.1, 0.2, 0.6])
    assert timed.answer == pytest.approx([2.0, 4.0, 2.0])  # the second was asked for again
    assert timed.total == pytest.approx([2.1, 4.2, 2.6]) and timed.failed == 0


@pytest.mark.parametrize("fault", [[BAD, BAD], [BadReply("cut off")], [Refused("no")]])
def test_an_answer_that_fails_is_timed_and_counted(clock, fault):
    timed = ask_all(["a?", "b?"], SlowSearch(clock, [0] * 3), SlowLLM(clock, [*fault, GOOD], 1.0))
    assert timed.failed == 1 and timed.total == [len(fault), 1.0]


def test_a_service_that_gives_out_stops_the_measurement(clock):
    with pytest.raises(CapReached):
        ask_all(["a?"], SlowSearch(clock, [0] * 2), SlowLLM(clock, [CapReached("cap")], 1.0))


def test_a_spread_is_the_mean_the_median_and_the_worst():
    assert Spread.of([1.0, 2.0, 6.0]) == Spread(mean=3.0, median=2.0, worst=6.0)


def test_the_peak_of_this_process_is_in_bytes():
    block = bytearray(50_000_000)
    assert len(block) < process_peak() < 100 * 2**30


def test_the_peak_of_each_gpu_is_read_only_if_a_model_used_one(monkeypatch):
    peaks = {0: 5, 1: 0}
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        max_memory_reserved=peaks.get,
        get_device_name=lambda n: "Some GPU",
    )
    monkeypatch.setitem(performance.sys.modules, "torch", SimpleNamespace(cuda=cuda))
    assert gpu_peaks() == {"cuda:0 Some GPU": 5}
    cuda.is_available = lambda: False
    assert gpu_peaks() == {}
    monkeypatch.delitem(performance.sys.modules, "torch")
    assert gpu_peaks() == {}


def test_the_index_size_is_that_of_the_saved_files(tmp_path):
    settings = with_stand_ins(load_grid(GRID))[1]
    folders = Folders(tmp_path)
    paths = sorted(folders.papers.iterdir())
    pipeline, report = Pipeline.ingest(paths, settings, build_stand_in_chunker(settings))
    pipeline.save(tmp_path / "index")
    assert index_bytes(pipeline) == sum(p.stat().st_size for p in (tmp_path / "index").iterdir())
    assert report.chunks == len(pipeline.chunks) and CHUNKS


# --- The script


@pytest.fixture
def measuring(tmp_path, monkeypatch):
    module = script("measure_performance")
    monkeypatch.setattr(module, "USAGE_FILE", tmp_path / "usage.json")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return module


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Invented inputs, and the final setup scored twice."""
    made = Folders(tmp_path)
    made.label(monkeypatch)
    setup = [with_stand_ins(load_grid(GRID))[1]]
    made.runs = []
    for name in ("one", "two"):
        run_grid(setup, inputs=made.inputs(), out=tmp_path / name)
        made.runs.append(tmp_path / name / f"{NAME}.json")
    (made.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    made.saved = tmp_path / "performance.json"
    return made


def argv(folders, *more, setup=NAME) -> list[str]:
    return [str(GRID), setup, "-p", str(folders.papers), "-q", str(folders.questions),
            "--runs", *map(str, folders.runs), "-o", str(folders.saved), *more]  # fmt: skip


def test_the_script_measures_the_setup_and_compares_its_two_runs(folders, measuring, capsys):
    assert measuring.main(argv(folders, "--fake")) == 0
    printed = capsys.readouterr().out
    assert "mean nothing" in printed and "Within 5%: pass" in printed
    assert "Every question got an answer" in printed
    text = folders.saved.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["setup"] == NAME and data["stand_in"] is True
    assert data["machine"]["processor"] and data["machine"]["cpus"]
    assert data["ingest"]["files"] == 3 and data["ingest"]["seconds"] > 0
    assert data["index_bytes"] > 0 and data["questions"] == 3
    # What ties the times to the results that they are shown beside.
    assert data["question_ids"] == ["tune-0", "tune-1", "tune-2"]
    assert data["made_from"] == load_result(folders.runs[0]).made_from
    for part in ("retrieval", "answer", "total"):
        found = data["seconds_per_question"][part]
        assert 0 <= found["mean"] <= found["worst"] and 0 <= found["median"] <= found["worst"]
    assert data["peak_memory_bytes"]["process"] > 10**6 and data["peak_memory_bytes"]["gpu"] == {}
    assert data["repeat"]["passed"] is True and len(data["repeat"]["changes"]) == 4
    for private in ("roof", "door", "About", ".pdf", str(folders.root)):
        assert private not in text


def test_a_second_measurement_does_not_replace_the_first(folders, measuring, capsys):
    folders.saved.write_text("{}", encoding="utf-8")
    assert measuring.main(argv(folders, "--fake")) == 1
    assert "exists" in capsys.readouterr().err
    assert folders.saved.read_text(encoding="utf-8") == "{}"


def test_runs_that_differ_too_much_are_a_failure_that_is_saved(folders, measuring, capsys):
    data = json.loads(folders.runs[1].read_text(encoding="utf-8"))
    data["metrics"]["mrr"] *= 0.9
    folders.runs[1].write_text(json.dumps(data), encoding="utf-8")
    assert measuring.main(argv(folders, "--fake")) == 1
    assert re.search(r"mrr.*MISS", capsys.readouterr().out)
    assert json.loads(folders.saved.read_text(encoding="utf-8"))["repeat"]["passed"] is False


@pytest.mark.parametrize(
    ("outside", "said"), [(8, "8 passages"), (1, "1 passage "), (0, "All passages")]
)
def test_what_nobody_labelled_in_the_second_run_is_told_beside_the_repeat(
    folders, measuring, capsys, outside, said
):
    edited(folders.runs[1], outside_pool=outside)
    assert measuring.main(argv(folders, "--fake")) == 0
    repeat = capsys.readouterr().out.split("The two runs of this setup:")[1]
    assert said in repeat and ("too low" in repeat) is bool(outside)
    assert json.loads(folders.saved.read_text("utf-8"))["repeat"]["outside_pool"] == outside


def test_a_question_without_an_answer_is_a_failure_that_is_saved(
    folders, measuring, monkeypatch, capsys
):
    quick = performance.Times([0.1, 0.1, 0.1], [0.1, 0.1, 0.1], 1)
    monkeypatch.setattr(measuring, "ask_all", lambda *a: quick)
    assert measuring.main(argv(folders, "--fake")) == 1
    assert "1 of the 3 questions got no answer" in capsys.readouterr().out
    assert json.loads(folders.saved.read_text("utf-8"))["failed"] == 1


def test_one_slow_question_misses_the_target(folders, measuring, monkeypatch, capsys):
    slow = performance.Times([0.1, 0.1, 0.1], [1.0, 1.0, 6.0], 0)
    monkeypatch.setattr(measuring, "ask_all", lambda *a: slow)
    assert measuring.main(argv(folders, "--fake")) == 1
    assert "on average: pass, and for the worst question: MISS" in capsys.readouterr().out
    assert folders.saved.exists()


def edited(path, **changes):
    made = load_result(path)
    path.write_text(made.model_copy(update=changes).model_dump_json(), encoding="utf-8")


@pytest.mark.parametrize("what", ["copy", "setup", "half", "index", "questions"])
def test_runs_that_are_not_two_of_this_setup_are_refused_before_a_question_is_asked(
    folders, measuring, monkeypatch, capsys, what
):
    monkeypatch.setattr(measuring, "ask_all", lambda *a: pytest.fail("asked"))
    setup, message = NAME, ""
    if what == "copy":
        shutil.copy(*folders.runs)
        message = "the same run"
    elif what == "setup":
        setup, message = "fixed-bm25", f"not of fixed-bm25 but of {NAME}"
    elif what == "half":
        for path in folders.runs:
            edited(path, half="held_out")
        message = "held-out"
    elif what == "questions":
        folders.write_questions("tune", 4)
        message = "other questions"
    else:
        folders.write_pdf("more.pdf", ["A chapter that is new."])
        message = "other PDFs or passages"
    assert measuring.main(argv(folders, "--fake", setup=setup)) == 1
    assert message in capsys.readouterr().err and not folders.saved.exists()


def test_a_paid_measurement_needs_the_key_before_any_slow_work(folders, measuring, capsys):
    assert measuring.main(argv(folders, "--paid", setup="fixed-dense-all-MiniLM-L6-v2")) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err and not folders.saved.exists()


def test_without_leave_to_pay_the_index_is_built_and_nothing_is_sent(
    folders, measuring, monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr("mp4.chunking.count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr("mp4.registry.STEmbedder", lambda name: HashEmbedder())
    for kind in ("fixed", "recursive", "semantic"):
        (folders.labels / kind / "tune.json").unlink()
    folders.label(monkeypatch, paid=True)
    name, setup = "fixed-dense-all-MiniLM-L6-v2", [load_grid(GRID)[1]]
    folders.runs = []
    for run in ("three", "four"):
        run_grid(setup, inputs=folders.inputs(stand_in=False), out=tmp_path / run)
        folders.runs.append(tmp_path / run / f"{name}.json")
    capsys.readouterr()
    assert measuring.main(argv(folders, setup=name)) == 0
    printed = capsys.readouterr().out
    assert (
        re.search(r"3 calls, about [\d,]+ input tokens", printed) and "Nothing was sent" in printed
    )
    assert not folders.saved.exists()
