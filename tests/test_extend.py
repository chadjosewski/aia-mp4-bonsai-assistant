import json
import re
import subprocess

import pytest
from test_experiment import GRID, ROOT, Folders, grid_file, script
from test_experiment import Judge as First
from test_relevance import CHUNKS, ROOF, TEXTS, Judge, Setup, no_client, question

from mp4 import extend as extend_module
from mp4 import relevance
from mp4.embedding import HashEmbedder
from mp4.experiment import experiment_id, load_grid, run_grid
from mp4.extend import extend, unjudged
from mp4.inputs import LabelsUnusable
from mp4.llm import CapReached
from mp4.registry import with_stand_ins
from mp4.relevance import (
    Extension,
    Judgement,
    LabelMismatch,
    Unlabelled,
    build_pools,
    ceiling,
    estimate,
    label,
    load_judged,
    load_labels,
    text_hash,
)
from mp4.spotcheck import score_sheet

__all__ = ["no_client"]  # a fixture
KINDS = ["fixed", "recursive", "semantic"]
QUESTIONS = [question(ROOF, id=f"q00{i}") for i in range(1, 6)]
FIRST = build_pools(QUESTIONS, [Setup(CHUNKS[2:4])], CHUNKS)  # 0 by its quote, 2 and 3
WIDER = build_pools(QUESTIONS, [Setup(CHUNKS[1:5])], CHUNKS)  # 1 and 4 are new, and 1 is the door


def labelled(out, pools=FIRST):
    label(QUESTIONS, pools, Judge(), out=out, model="m", base_url=None)
    return load_judged(out)


def run(llm, out, pools=WIDER, **options):
    given = {"out": out, "chunks": CHUNKS, "setups": ["s1"], "reason": "A reranker.",
             "model": "m", "base_url": None, **options}  # fmt: skip
    return extend(QUESTIONS, pools, llm, **given)


def test_only_passages_without_a_verdict_are_asked_about_and_the_rest_stays(tmp_path):
    before, llm = labelled(tmp_path), Judge()
    assert run(llm, tmp_path) == {q.id: {CHUNKS[0].id, CHUNKS[1].id} for q in QUESTIONS}
    assert len(llm.prompts) == 5
    for prompt in llm.prompts:
        assert {n for n, text in enumerate(TEXTS) if text in prompt} == {1, 4}
        assert "2 passages" not in prompt and "new" not in prompt
    for old, now in zip(before, load_judged(tmp_path), strict=True):
        assert now.judgements[:3] == old.judgements and now.made_from == old.made_from
        [extension] = now.extensions
        assert extension.added == [j.chunk_id for j in now.judgements[3:]]
        assert set(extension.added) == {CHUNKS[1].id, CHUNKS[4].id}
        assert (extension.setups, extension.reason) == (["s1"], "A reranker.")


def test_the_estimate_is_of_the_new_passages_only(tmp_path):
    new = unjudged(WIDER, labelled(tmp_path))
    assert sum(len(p.chunks) for p in new.values()) == 10
    asked = [q for q in QUESTIONS if q.id in new]
    assert 0 < estimate(asked, new).tokens < estimate(QUESTIONS, WIDER).tokens


def test_nothing_new_asks_and_changes_nothing(tmp_path):
    labelled(tmp_path)
    run(Judge(), tmp_path)
    before, llm = (tmp_path / "tune.json").read_bytes(), Judge()
    run(llm, tmp_path, reason="Again.")
    run(llm, tmp_path, FIRST)
    assert llm.prompts == [] and (tmp_path / "tune.json").read_bytes() == before


def test_labels_are_extended_more_than_once_and_the_first_run_still_continues(tmp_path):
    labelled(tmp_path)
    run(Judge(), tmp_path)
    all_of_them = build_pools(QUESTIONS, [Setup(CHUNKS)], CHUNKS)
    llm = Judge()
    run(llm, tmp_path, all_of_them, reason="More.")
    assert all(TEXTS[5] in p and TEXTS[4] not in p for p in llm.prompts)
    assert [len(e.added) for e in load_judged(tmp_path)[0].extensions] == [2, 1]
    llm = Judge()
    label(QUESTIONS, FIRST, llm, out=tmp_path, model="m", base_url=None)
    assert llm.prompts == []


def test_an_extension_that_stopped_goes_on_without_asking_again(tmp_path):
    labelled(tmp_path)
    with pytest.raises(CapReached):
        run(Judge({3: CapReached("cap")}), tmp_path)
    assert [len(q.extensions) for q in load_judged(tmp_path)] == [1, 1, 0, 0, 0]
    llm = Judge()
    run(llm, tmp_path)
    assert len(llm.prompts) == 3 and all(q.extensions for q in load_judged(tmp_path))


def test_a_question_without_a_complete_reply_keeps_its_earlier_labels(tmp_path):
    before = labelled(tmp_path)
    with pytest.raises(Unlabelled, match="q002"):
        run(Judge({n: lambda verdicts: verdicts[1:] for n in (2, 3, 4)}), tmp_path)
    after = load_judged(tmp_path)
    assert after[1] == before[1] and [len(q.extensions) for q in after] == [1, 0, 1, 1, 1]


@pytest.mark.parametrize(
    ("change", "what"),
    [
        ({"model": "other"}, "model"),
        ({"base_url": "http://localhost:1/v1"}, "server"),
        ({"chunks": CHUNKS[:5]}, "documents and chunks"),
    ],
)
@pytest.mark.parametrize("extended", [False, True])
def test_another_model_server_or_text_is_refused_before_any_call(tmp_path, change, what, extended):
    labelled(tmp_path)
    if extended:
        run(Judge(), tmp_path)
    llm = Judge()
    with pytest.raises(LabelMismatch, match=what):
        run(llm, tmp_path, **change)
    assert llm.prompts == []


@pytest.mark.parametrize("what", ["prompt", "message", "reply"])
def test_another_prompt_wrapper_or_schema_is_refused(tmp_path, monkeypatch, what):
    labelled(tmp_path)
    if what == "prompt":
        path = tmp_path / relevance.PROMPT.name
        path.write_text("Judge.", encoding="utf-8")
        monkeypatch.setattr(relevance, "PROMPT", path)
        monkeypatch.setattr(extend_module, "PROMPT", path)
    elif what == "message":
        real = relevance.build_prompt
        monkeypatch.setattr(relevance, "build_prompt", lambda q, p: real(q, p) + "!")
    else:
        monkeypatch.setattr(relevance.Verdicts, "model_json_schema", dict)
    with pytest.raises(LabelMismatch, match=f"another {what}"):
        run(Judge(), tmp_path)


def test_a_reworded_question_or_a_changed_pool_is_refused(tmp_path):
    labelled(tmp_path)
    reworded = [q.model_copy(update={"question": "Else?"}) for q in QUESTIONS]
    with pytest.raises(LabelMismatch, match="question"):
        extend(reworded, WIDER, Judge(), out=tmp_path, chunks=CHUNKS, setups=[], reason="r",
               model="m", base_url=None)  # fmt: skip
    path = tmp_path / "tune.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[0]["judgements"][0]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LabelMismatch, match="q001.*pool"):
        run(Judge(), tmp_path)


def test_incomplete_labels_are_not_extended(tmp_path):
    label(QUESTIONS[:4], FIRST, Judge(), out=tmp_path, model="m", base_url=None)
    with pytest.raises(LabelMismatch, match="not complete"):
        run(Judge(), tmp_path)


def test_an_extension_needs_a_reason_and_one_half(tmp_path):
    labelled(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        run(Judge(), tmp_path, reason=" ")
    with pytest.raises(ValueError, match="not of the held_out half"):
        run(Judge(), tmp_path, half="held_out")


# --- The script

TRIALS = [
    {"change": {"retriever.kind": "hybrid", "retriever.alpha": alpha}, "reason": "Weights."}
    for alpha in (0.3, 0.7)
] + [{"change": {"reranker.model": "org/some-reranker"}, "reason": "Reorders the top 20."}]


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Enough invented pages that the top 20 of a search hold more than its top 10."""
    made = Folders(tmp_path)
    more = [f"Part {n} of the roof has a gate and a label." for n in range(40)]
    made.write_pdf("more.pdf", more)
    made.label(monkeypatch)
    (tmp_path / "trials.yaml").write_text(json.dumps({"trials": TRIALS}), encoding="utf-8")
    return made


def argv(folders, *more, grid=GRID) -> list[str]:
    return [str(folders.papers), "-q", str(folders.questions), "-o", str(folders.labels),
            "--extend", str(grid), *more]  # fmt: skip


BASE_NAME = "fixed-hybrid-a0.5-hash-bow-256"


def trials(folders) -> tuple[str, ...]:
    return ("--setup", BASE_NAME, "--trials", str(folders.root / "trials.yaml"),
            "--reason", "The improvement loop.")  # fmt: skip


def test_the_script_labels_what_the_trials_can_reach_and_nothing_is_outside_the_pool(
    folders, no_client, tmp_path, monkeypatch, capsys
):
    (folders.questions / "held_out.json").write_text("not to be read", encoding="utf-8")
    before = {kind: (folders.labels / kind / "tune.json").read_bytes() for kind in KINDS}
    llm = Judge()
    monkeypatch.setattr(no_client, "_StandIn", lambda: llm)
    assert no_client.main(argv(folders, *trials(folders), "--fake")) == 0
    printed = capsys.readouterr().out
    assert "new passages" in printed and "input tokens" in printed and llm.prompts
    after = {kind: (folders.labels / kind / "tune.json").read_bytes() for kind in KINDS}
    assert after["fixed"] != before["fixed"]
    assert after["recursive"] == before["recursive"] and after["semantic"] == before["semantic"]
    assert len(load_judged(folders.labels / "fixed")[0].extensions[0].setups) == 6

    grid = with_stand_ins(load_grid(GRID))
    base = next(s for s in grid if experiment_id(s) == BASE_NAME)
    tried = [
        base.changed(retriever={"alpha": alpha}, reranker={"model": model})
        for alpha in (0.3, 0.5, 0.7)
        for model in (None, "hash-rerank-some-reranker")
    ]
    made = run_grid([*grid, *(t for t in tried if t != base)], inputs=folders.inputs(),
                    out=tmp_path / "out")  # fmt: skip
    assert [r.outside_pool for r in made] == [0] * 20
    assert all(r.labelled for m in made for q in m.query_results for r in q.retrieved)


def test_the_script_extends_for_a_whole_grid(folders, no_client, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(no_client, "_StandIn", Judge)
    grid = grid_file(tmp_path / "g", chunker__kind=KINDS, reranker__model=["a-reranker"])
    before = {kind: (folders.labels / kind / "tune.json").read_bytes() for kind in KINDS}
    assert no_client.main(argv(folders, "--reason", "r", "--fake", grid=grid)) == 0
    for kind in KINDS:
        assert (folders.labels / kind / "tune.json").read_bytes() != before[kind]
    assert capsys.readouterr().out.count("new passages") >= 3


def test_without_leave_to_pay_the_new_passages_are_counted_and_nothing_is_sent(
    folders, no_client, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("mp4.chunking.count_tokens", lambda text: len(text.split()))
    monkeypatch.setattr("mp4.registry.STEmbedder", lambda name: HashEmbedder())
    for kind in KINDS:
        (folders.labels / kind / "tune.json").unlink()
    folders.label(monkeypatch, paid=True)
    monkeypatch.setattr(no_client, "CACHE", tmp_path / "cache")
    grid = grid_file(tmp_path / "g", reranker__model=["hash-rerank-x"])
    before = (folders.labels / "fixed" / "tune.json").read_bytes()
    assert no_client.main(argv(folders, "--reason", "r", grid=grid)) == 0
    printed = capsys.readouterr().out
    assert "new passages" in printed and "Nothing was sent" in printed and not backups(folders)
    assert (folders.labels / "fixed" / "tune.json").read_bytes() == before


def test_the_held_out_half_is_extended_only_by_name_and_shows_no_result(
    folders, no_client, monkeypatch, capsys
):
    folders.label(monkeypatch, "held_out")
    tune = (folders.labels / "fixed" / "tune.json").read_bytes()
    capsys.readouterr()
    more = (*trials(folders), "--fake", "--half", "held_out")
    assert no_client.main(argv(folders, *more)) == 0
    printed = capsys.readouterr().out
    assert "new passages" in printed and "Best possible" not in printed
    assert "relevant chunk" not in printed
    assert (folders.labels / "fixed" / "tune.json").read_bytes() == tune
    assert load_judged(folders.labels / "fixed", "held_out")[0].extensions


class Stops(First):
    """Calls all that it is asked about relevant, and gives another reply to the calls listed."""

    def __init__(self, faults: dict[int, object]):
        super().__init__(99)
        self.faults, self.calls = faults, 0

    def structured(self, *args, **kwargs):
        self.calls += 1
        made = super().structured(*args, **kwargs)
        fault = self.faults.get(self.calls)
        if isinstance(fault, BaseException):
            raise fault
        return made.model_copy(update={"verdicts": made.verdicts[1:]}) if fault else made


def recall(folders) -> float:
    return ceiling(load_labels(folders.labels / "fixed"))[1]


def backups(folders) -> list:
    return sorted(p for p in folders.root.iterdir() if "-before-" in p.name)


@pytest.mark.parametrize(
    ("faults", "said"),
    [
        ({3: CapReached("cap")}, "same command continues"),
        ({2: "a", 3: "b", 4: "c"}, "asks for the"),
    ],
    ids=["cap", "incomplete replies"],
)
def test_an_extension_that_stops_below_the_ceiling_goes_on_and_finishes(
    folders, no_client, monkeypatch, capsys, faults, said
):
    llm = Stops(faults)
    monkeypatch.setattr(no_client, "_StandIn", lambda: llm)
    command = argv(folders, *trials(folders), "--fake")
    before = {p.name: p.read_bytes() for p in (folders.labels / "fixed").iterdir()}
    assert no_client.main(command) == 1
    assert said in capsys.readouterr().err and recall(folders) < 0.9
    done = [bool(q.extensions) for q in load_judged(folders.labels / "fixed")]
    assert sum(done) == 2
    llm = Stops({})
    assert no_client.main(command) == 1  # the ceiling is still checked when all is labelled
    assert "ceiling is missed for fixed" in capsys.readouterr().err
    assert llm.calls == 1 and all(q.extensions for q in load_judged(folders.labels / "fixed"))
    # One backup for the two, of the labels as they were before the first.
    [backup] = backups(folders)
    assert {p.name: p.read_bytes() for p in (backup / "fixed").iterdir()} == before
    with pytest.raises(LabelsUnusable, match="ceiling"):
        run_grid(with_stand_ins(load_grid(GRID))[:1], inputs=folders.inputs(),
                 out=folders.root / "out")  # fmt: skip


def test_labels_below_the_ceiling_are_extended_further_in_either_half(
    folders, no_client, tmp_path, monkeypatch, capsys
):
    folders.label(monkeypatch, "held_out")
    monkeypatch.setattr(no_client, "_StandIn", lambda: Stops({}))
    assert no_client.main(argv(folders, *trials(folders), "--fake")) == 1
    assert recall(folders) < 0.9
    grid = grid_file(tmp_path / "g", reranker__model=["another"])
    assert no_client.main(argv(folders, "--reason", "More.", "--fake", grid=grid)) == 1
    assert len(load_judged(folders.labels / "fixed")[0].extensions) == 2
    capsys.readouterr()
    more = (*trials(folders), "--fake", "--half", "held_out")
    assert no_client.main(argv(folders, *more)) == 0
    said = "".join(capsys.readouterr())
    assert "Best possible" not in said and "is missed" not in said
    assert all(q.extensions for q in load_judged(folders.labels / "fixed", "held_out"))


def test_other_faults_in_the_labels_still_stop_an_extension(folders, no_client, capsys):
    path = folders.labels / "fixed" / "tune.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8"))[1:]), encoding="utf-8")
    assert no_client.main(argv(folders, *trials(folders), "--fake")) == 1
    assert "incomplete" in capsys.readouterr().err and backups(folders) == []


# --- The backup


def test_the_whole_folder_is_copied_once_for_each_extension_and_the_place_is_printed(
    folders, no_client, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(no_client, "_StandIn", Judge)
    (folders.labels / "fixed" / "held_out.json").write_bytes(b"\xff not to be parsed")
    files = {p.relative_to(folders.labels): p.read_bytes()
             for p in folders.labels.rglob("*") if p.is_file()}  # fmt: skip
    command = argv(folders, *trials(folders), "--fake")
    assert no_client.main(command) == 0
    [first] = backups(folders)
    assert first.parent == folders.labels.parent
    assert re.fullmatch(r"labels-before-\d{4}-\d\d-\d\d-[0-9a-f]{8}", first.name)
    assert str(first) in capsys.readouterr().out
    kept = {p.relative_to(first): p.read_bytes() for p in first.rglob("*") if p.is_file()}
    assert kept == files

    assert no_client.main(command) == 0  # nothing new, so nothing is written
    assert backups(folders) == [first]
    grid = grid_file(tmp_path / "g", reranker__model=["another"])
    assert no_client.main(argv(folders, "--reason", "More.", "--fake", grid=grid)) == 0
    assert len(backups(folders)) == 2


def test_an_extension_that_stopped_before_its_first_save_is_not_copied_again(
    folders, no_client, monkeypatch
):
    llm = Stops({1: CapReached("cap"), 2: CapReached("cap")})
    monkeypatch.setattr(no_client, "_StandIn", lambda: llm)
    for _ in range(3):
        no_client.main(argv(folders, *trials(folders), "--fake"))
    assert llm.calls == 5 and len(backups(folders)) == 1


def test_the_same_extension_of_other_labels_gets_a_backup_of_its_own(
    folders, no_client, monkeypatch
):
    monkeypatch.setattr(no_client, "_StandIn", Judge)
    command = argv(folders, *trials(folders), "--fake")
    assert no_client.main(command) == 0
    [first] = backups(folders)
    kept = (first / "fixed" / "tune.json").read_bytes()
    (folders.labels / "fixed" / "tune.json").unlink()
    folders.label(monkeypatch, relevant=2)
    monkeypatch.setattr(no_client, "_StandIn", Judge)
    assert no_client.main(command) == 0
    assert len(backups(folders)) == 2 and (first / "fixed" / "tune.json").read_bytes() == kept


def test_a_backup_that_lost_a_file_does_not_count_as_one(folders, no_client, monkeypatch):
    monkeypatch.setattr(no_client, "_StandIn", lambda: Stops({1: CapReached("cap")}))
    for kept in (1, 2):
        no_client.main(argv(folders, *trials(folders), "--fake"))
        assert len(backups(folders)) == kept
        (backups(folders)[0] / "fixed" / "tune.json").unlink(missing_ok=True)


def test_a_copy_that_breaks_off_is_no_backup_and_stops_the_extension(
    folders, no_client, monkeypatch, capsys
):
    def breaks(source, target, **kwargs):
        target.mkdir()
        raise OSError("disk full")

    before = (folders.labels / "fixed" / "tune.json").read_bytes()
    monkeypatch.setattr(extend_module.shutil, "copytree", breaks)
    assert no_client.main(argv(folders, *trials(folders), "--fake")) == 1
    assert "disk full" in capsys.readouterr().err and backups(folders) == []
    assert (folders.labels / "fixed" / "tune.json").read_bytes() == before


def test_backups_beside_the_labels_are_not_for_the_repository():
    path = "data/labels-before-2026-01-02-0a1b2c3d/fixed/tune.json"
    found = subprocess.run(["git", "-C", str(ROOT), "check-ignore", path], check=False)
    assert found.returncode == 0


def test_a_sheet_that_the_author_filled_still_scores_after_an_extension(
    folders, no_client, tmp_path, capsys
):
    openpyxl = pytest.importorskip("openpyxl")
    for kind in KINDS:
        (folders.labels / kind / "tune.json").unlink()
    sheet = tmp_path / "sheet.xlsx"
    common = [str(folders.papers), "-q", str(folders.questions), "-o", str(folders.labels)]
    assert no_client.main([*common, "--fake", "--sheet", str(sheet)]) in (0, 1)
    book = openpyxl.load_workbook(sheet)
    for row in range(2, 32):
        book.active.cell(row, 5).value = "yes"
    book.save(sheet)
    before = score_sheet(sheet, {k: load_judged(folders.labels / k) for k in KINDS})
    for kind in KINDS:  # as if every setup had found every passage, with a verdict for each
        found = load_judged(folders.labels / kind)
        extra = CHUNKS[1:6]
        judgements = [Judgement(chunk_id=c.id, text=text_hash(c.content), relevant=n % 2 == 0,
                                source="model") for n, c in enumerate(extra)]  # fmt: skip
        extension = Extension(setups=[], reason="r", made_from={}, added=[c.id for c in extra])
        more = [q.model_copy(update={"judgements": [*q.judgements, *judgements],
                                     "extensions": [extension]}) for q in found]  # fmt: skip
        path = folders.labels / kind / "tune.json"
        path.write_text(json.dumps([q.model_dump(mode="json") for q in more]), encoding="utf-8")
    assert score_sheet(sheet, {k: load_judged(folders.labels / k) for k in KINDS}) == before


def test_an_extension_that_lowers_the_ceiling_too_far_is_a_failure(
    folders, no_client, monkeypatch, capsys
):
    monkeypatch.setattr(no_client, "_StandIn", lambda: First(10))  # all that is new is relevant
    assert no_client.main(argv(folders, *trials(folders), "--fake")) == 1
    assert "ceiling is missed for fixed" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        (),  # no reason
        ("--reason", "r", "--trials", "t"),  # from which setup?
        ("--reason", "r", "--fake", "--sheet", "s.xlsx"),
        ("--reason", "r", "--score", "s.xlsx"),
    ],
)
def test_extension_flags_that_do_not_go_together_are_refused(folders, flags):
    with pytest.raises(SystemExit):
        script("make_labels").main(argv(folders, *flags))


def test_a_setup_that_is_not_in_the_grid_is_named(folders, no_client, capsys):
    assert no_client.main(argv(folders, "--reason", "r", "--fake", "--setup", "nothing")) == 1
    assert BASE_NAME in capsys.readouterr().err
    with pytest.raises(SystemExit):
        no_client.main([*argv(folders, "--fake")[:5], "--setup", "x", "--fake"])
