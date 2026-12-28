import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pymupdf
import pytest

from mp4.curate import Review, Section
from mp4.load import find_headings, load_pdf
from mp4.render import (
    approved,
    chapter_files,
    check_author_calls,
    compare,
    read_author_calls,
    render_chapter,
)

openpyxl = pytest.importorskip("openpyxl")
try:
    import weasyprint  # noqa: F401

    MISSING = ""
except (ImportError, OSError) as exc:  # OSError: installed, but its system libraries are not
    MISSING = f"WeasyPrint cannot be loaded: {exc}"
renders = pytest.mark.skipif(bool(MISSING), reason=MISSING)

TABS = ("1 Look at these first", "2 Left out", "3 Kept")


def section(name, text="Some words to read.", path=None, chapter="1. Walls", **kw):
    path = path or [name]
    fields = {
        "id": f"v1/{kw.get('page', 'part/001.md')}/{name}",
        "page": "part/001.md",
        "volume": "V",
        "part": "P",
        "chapter": chapter,
        "title": path[-1],
        "heading_path": [chapter, *path],
        "kind": "chapter",
        "content_type": "concept",
        "text": text,
        "words": len(text.split()),
        "verdict": "keep",
        "reason": "default",
    }
    return Section(**{**fields, **kw})


def review(verdict):
    return Review(verdict=verdict, reason="r", content_type="concept")


def workbook(path: Path, rows: dict[str, list[tuple[str, str]]], tabs=TABS) -> Path:
    book = openpyxl.Workbook()
    book.active.title = "Start here"
    for tab in tabs:
        sheet = book.create_sheet(tab)
        sheet.append(["Chapter", "Your call", "ID"])
        for call, ident in rows.get(tab, []):
            sheet.append(["c", call, ident])
    book.save(path)
    return path


def test_the_authors_call_beats_the_agents_and_theirs_beats_the_draft():
    sections = [section(n, verdict=v) for n, v in (("a", "keep"), ("b", "keep"), ("c", "exclude"))]
    ids = [s.id for s in sections]
    agent = {ids[0]: review("exclude"), ids[1]: review("exclude"), ids[2]: review("exclude")}
    author = {ids[0]: "keep", ids[1]: "", ids[2]: ""}
    assert [s.id for s in approved(sections, agent, author)] == [ids[0]]
    assert [s.id for s in approved(sections, {ids[2]: review("keep")}, {})] == ids
    assert [s.id for s in approved(sections, {}, {ids[0]: "exclude"})] == [ids[1]]


def test_calls_are_read_from_all_three_tabs(tmp_path):
    path = workbook(
        tmp_path / "r.xlsx",
        {TABS[0]: [("Keep", "a")], TABS[1]: [(" leave out ", "b")], TABS[2]: [(None, "c")]},
    )
    assert read_author_calls(path) == {"a": "keep", "b": "exclude", "c": ""}


@pytest.mark.parametrize(
    "rows, message",
    [
        ({TABS[2]: [("Maybe", "a")]}, "'Maybe'.*a"),
        ({TABS[0]: [("Keep", None)]}, "no ID"),
        ({TABS[0]: [("Keep", "a")], TABS[2]: [("Leave out", "a")]}, "twice.*a|a.*twice"),
    ],
)
def test_a_workbook_that_cannot_be_trusted_is_refused(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        read_author_calls(workbook(tmp_path / "r.xlsx", rows))


def test_a_workbook_without_a_tab_is_refused(tmp_path):
    with pytest.raises(ValueError, match="3 Kept"):
        read_author_calls(workbook(tmp_path / "r.xlsx", {}, tabs=TABS[:2]))


def test_unknown_and_missing_ids_are_named():
    sections = [section("a"), section("b")]
    a, b = (s.id for s in sections)
    check_author_calls(sections, {a: "", b: "keep"})
    with pytest.raises(ValueError, match="nope"):
        check_author_calls(sections, {a: "", b: "", "nope": "keep"})
    with pytest.raises(ValueError, match=b):
        check_author_calls(sections, {a: ""})
    with pytest.raises(ValueError, match="nope"):
        approved(sections, {}, {"nope": "keep"})
    with pytest.raises(ValueError, match="nope"):
        approved(sections, {"nope": review("keep")}, {})


def test_files_are_numbered_in_book_order_and_an_excluded_chapter_keeps_its_number():
    a = section("a", page="p/001.md", chapter="1. Walls")
    b = section("b", page="p/002.md", chapter="2. Slabs & floors")
    c = section("c", page="reference/x.md", chapter="Costing and Scheduling")
    files = chapter_files([a, b, c], [a, c])
    assert [(name, [s.id for s in chosen]) for name, chosen in files] == [
        ("001-walls.pdf", [a.id]),
        ("002-slabs-floors.pdf", []),
        ("003-costing-and-scheduling.pdf", [c.id]),
    ]


HARD = """Opening words, a `__init__` method and an office's figure ﬁrst.

| Operator | What it does | Setting |
| --- | --- | --- |
| `bim.perform_quantity_take_off` | Edits the activities of a group of loads | \
`calculate_cost_item_resource_value` |

```python
def check_outline(points) -> list[tuple[tuple[float, float], tuple[float, float], float]]:
    path = "Foundation\\Blender\\5.2\\extensions\\.local\\lib\\python3.13\\site-packages\\bonsai"
    <name>External walls have handover data</name>
```

1. Open the file.
    1. Choose the folder.
    2. Press **Ctrl+S**.
2. Read the `IfcTask`s.

A note between the steps.

3. Close the file.

#### A deeper heading

The last words, 42."""


@renders
def test_tables_code_and_nested_steps_survive_a_round_trip(tmp_path):
    sections = [section("a", HARD)]
    out = render_chapter(sections, tmp_path / "001-walls.pdf", "the notice")
    assert compare(out, sections) == []
    text = load_pdf(out).content
    for expected in (
        "perform_quantity_take_off",
        "Edits the activities",
        "<name>External walls have handover data</name>",
        "figure first",
    ):
        assert expected in text
    assert text.index("Choose the folder") < text.index("Read the") < text.index("3. Close")
    with pymupdf.open(out) as pdf:
        for page in pdf:
            assert all(page.rect.contains(pymupdf.Rect(w[:4])) for w in page.get_text("words"))


@renders
def test_a_table_too_wide_for_the_page_gets_a_wider_one(tmp_path):
    names = [f"ifcopenshell.api.structural.edit_structural_item_{n}" for n in ("axis", "node")]
    table = f"| A | B | C |\n| --- | --- | --- |\n| `{names[0]}` | `{names[1]}` | Upstream |"
    sections = [section("a", table)]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    with pymupdf.open(out) as pdf:
        assert pdf[0].rect.width > pdf[0].rect.height
    assert compare(out, sections) == []


@renders
def test_a_word_too_long_for_any_page_is_still_whole_or_refused(tmp_path):
    sections = [section("a", "| A | B |\n| --- | --- |\n" + f"| {'x' * 150} | {'y' * 150} |")]
    with pytest.raises(ValueError, match="runs off the page"):
        render_chapter(sections, tmp_path / "a.pdf", "n")
    assert not (tmp_path / "a.pdf").exists()


@renders
def test_a_number_that_ends_a_page_is_not_lost(tmp_path):
    rows = "".join(f"| row {i} | {i} |\n" for i in range(150))
    sections = [section("a", f"| Name | Count |\n| --- | --- |\n{rows}")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert compare(out, sections) == []


@renders
def test_a_word_is_never_wrapped_at_its_own_punctuation(tmp_path):
    words = ["command-line", "hide/show/isolate", "1:100–1:200", "din277-2/2024.0.1.", "--force"]
    lines = [" ".join(["x" * n, word]) for word in words for n in range(60, 80)]
    text = "\n\n".join(lines) + "\n\n```\n" + "\n".join(lines) + "\n```\n\n"
    text += "\n\n".join(f"{'x' * n} `{word}`" for word in words for n in range(55, 75))
    heading = "From a recorded replay to a read-only live pilot, and on to the next one"
    out = render_chapter([section("a", text, [heading])], tmp_path / "a.pdf", "n")
    found = load_pdf(out).content.split()
    for word in words:
        assert found.count(word) == 60, word
    assert "read-only" in found


@renders
def test_compare_reports_what_is_missing_and_what_was_added(tmp_path):
    out = render_chapter([section("a", "one two three")], tmp_path / "a.pdf", "n")
    (difference,) = compare(out, [section("a", "one two four three")])
    assert "four" in difference and "/a" in difference
    assert compare(out, [section("a", "one three")])


@renders
def test_long_tables_do_not_repeat_their_header_on_the_next_page(tmp_path):
    rows = "".join(f"| row{i} | value {i} |\n" for i in range(150))
    sections = [section("a", f"| Heading | Meaning |\n| --- | --- |\n{rows}")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert load_pdf(out).metadata["page_count"] > 1
    assert compare(out, sections) == []


@renders
def test_headings_are_read_back_at_their_levels(tmp_path):
    long = "A heading long enough that it has to wrap onto a second line of the page, bim.x"
    sections = [
        section("a", "Text.\n\n# Not a chapter\n\nMore.\n\n## Not a section\n\nEnd.", ["Alpha"]),
        section("b", "Part text.", ["Beta", long]),
        section("c", "Deep text.", ["Beta", "Gamma", "Delta"]),
        section("d", "Again.", ["Alpha"]),
    ]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    found = [(level, title) for _, level, title in find_headings(out, load_pdf(out))]
    assert found == [
        (1, "1. Walls"),
        (2, "Alpha"),
        (3, "Not a chapter"),
        (3, "Not a section"),
        (2, "Beta"),
        (3, long),
        (3, "Gamma › Delta"),
        (2, "Alpha"),
    ]
    assert compare(out, sections) == []


@renders
def test_the_notice_is_in_the_metadata_and_not_in_the_text(tmp_path):
    out = render_chapter([section("a")], tmp_path / "a.pdf", "CC BY-NC-SA 4.0, commit abc123")
    with pymupdf.open(out) as pdf:
        assert "abc123" in pdf.metadata["subject"]
        assert pdf.metadata["title"] == "1. Walls"
        assert pdf.metadata["author"]
    assert "abc123" not in load_pdf(out).content


@renders
def test_nothing_to_render_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no sections"):
        render_chapter([], tmp_path / "a.pdf", "n")


def script():
    path = Path(__file__).parents[1] / "scripts" / "build_pdfs.py"
    spec = importlib.util.spec_from_file_location("build_pdfs_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def corpus(root: Path, calls: dict[str, str]) -> Path:
    sections = [
        section("a", page="p/001.md"),
        section("b", page="p/002.md", chapter="2. Slabs"),
    ]
    (root / "review").mkdir(parents=True)
    (root / "sections.jsonl").write_text("".join(s.model_dump_json() + "\n" for s in sections))
    (root / "agent-verdicts.jsonl").write_text(
        "".join(json.dumps({"id": s.id, **review("keep").model_dump()}) + "\n" for s in sections)
    )
    (root / "summary.json").write_text(json.dumps({"edition": "v9", "commit": "abc123"}))
    workbook(root / "review" / "r.xlsx", {TABS[2]: [(calls.get(s.id, ""), s.id) for s in sections]})
    return root


@renders
def test_the_script_lists_an_excluded_chapter_and_removes_its_old_file(tmp_path, capsys):
    build, out = script(), tmp_path / "papers"
    build.main([str(corpus(tmp_path / "one", {})), "-o", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["001-walls.pdf", "002-slabs.pdf", "NOTICE.md"]
    assert "abc123" in (out / "NOTICE.md").read_text(encoding="utf-8")
    first = (out / "001-walls.pdf").read_bytes()

    again = corpus(tmp_path / "two", {"v1/p/002.md/b": "Leave out"})
    capsys.readouterr()
    build.main([str(again), "-o", str(out)])
    printed = capsys.readouterr().out
    assert "no approved section" in printed and "002-slabs.pdf" in printed
    assert sorted(p.name for p in out.iterdir()) == ["001-walls.pdf", "NOTICE.md"]
    assert (out / "001-walls.pdf").read_bytes() == first


@renders
def test_only_the_named_chapters_are_built(tmp_path):
    build, out = script(), tmp_path / "papers"
    root = corpus(tmp_path / "c", {})
    build.main([str(root), "-o", str(out), "--only", "002"])
    assert sorted(p.name for p in out.iterdir()) == ["002-slabs.pdf", "NOTICE.md"]
    with pytest.raises(SystemExit, match="007"):
        build.main([str(root), "-o", str(out), "--only", "007"])


@renders
def test_two_builds_in_separate_processes_are_identical(tmp_path):
    code = (
        "import sys; from pathlib import Path; from mp4.render import render_chapter\n"
        "from mp4.curate import Section\n"
        "render_chapter([Section.model_validate_json(sys.argv[2])], Path(sys.argv[1]), 'n')"
    )
    built = []
    for seed, name in (("1", "a.pdf"), ("2", "b.pdf")):
        out = tmp_path / name
        subprocess.run(
            [sys.executable, "-c", code, str(out), section("a", HARD).model_dump_json()],
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        built.append(out.read_bytes())
        time.sleep(1.1)  # a timestamp in a PDF or an embedded font has a one-second grain
    assert built[0] == built[1]
