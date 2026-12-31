import builtins
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pymupdf
import pytest

from mp4 import files
from mp4.curate import Review, Section
from mp4.load import find_headings, load_pdf
from mp4.render import (
    Comparison,
    MissingDependency,
    OutputLocked,
    approved,
    by_eye,
    chapter_files,
    check_author_calls,
    compare,
    read_author_calls,
    reader_text,
    render_chapter,
)

openpyxl = pytest.importorskip("openpyxl")
try:
    import weasyprint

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
    assert compare(out, sections)[:2] == ([], [])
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
    assert compare(out, sections)[:2] == ([], [])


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
    assert compare(out, sections)[:2] == ([], [])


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
    (difference,) = compare(out, [section("a", "one two four three")]).differences
    assert "four" in difference and "/a" in difference
    assert compare(out, [section("a", "one three")]).differences


@renders
def test_long_tables_do_not_repeat_their_header_on_the_next_page(tmp_path):
    rows = "".join(f"| row{i} | value {i} |\n" for i in range(150))
    sections = [section("a", f"| Heading | Meaning |\n| --- | --- |\n{rows}")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert load_pdf(out).metadata["page_count"] > 1
    assert compare(out, sections)[:2] == ([], [])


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
    assert compare(out, sections)[:2] == ([], [])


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
def test_a_first_build_that_breaks_off_leaves_a_folder_that_the_next_one_clears(
    tmp_path, monkeypatch
):
    build, out = script(), tmp_path / "papers"
    real = build.render_chapter

    def breaks(group, path, notice):
        if path.name.startswith("002"):
            raise KeyboardInterrupt
        return real(group, path, notice)

    with monkeypatch.context() as patch:
        patch.setattr(build, "render_chapter", breaks)
        with pytest.raises(KeyboardInterrupt):
            build.main([str(corpus(tmp_path / "one", {})), "-o", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["001-walls.pdf", "NOTICE.md"]
    again = corpus(tmp_path / "two", {"v1/p/001.md/a": "Leave out"})
    build.main([str(again), "-o", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["002-slabs.pdf", "NOTICE.md"]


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


# --- the check sees every character ---

SYMBOLS = r"""Open C:\_Repos\*.ifc and 2*3*4 now, or "%APPDATA%\*.ini" and \\nas\share\_old.

It reads **Saved\*** and *None h\**, filters \*.ifc, then **bold *and italic* bold**.

| Pattern | Meaning |
| --- | --- |
| `a\|b` | either \| or **neither** |

> 1. Quote `x >= 5` &amp; `&amp;`, offset -3.

```text
| --- |
# not a heading * `tick`
```
"""


@renders
def test_backslashes_and_asterisks_are_read_as_a_reader_sees_them(tmp_path):
    sections = [section("a", SYMBOLS)]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    text = " ".join(load_pdf(out).content.split())
    for seen in (
        r'Open C:\_Repos\*.ifc and 2*3*4 now, or "%APPDATA%\*.ini" and \\nas\share\_old.',
        "It reads Saved* and None h*, filters *.ifc, then bold and italic bold.",
        "a|b either | or neither",
        "1. Quote x >= 5 & &amp;, offset -3.",
        "| --- | # not a heading * `tick`",
    ):
        assert seen in text
    assert compare(out, sections)[:2] == ([], [])


@renders
@pytest.mark.parametrize(
    "printed, approved_text",
    [
        ("x >= 5", "x <= 5"),
        ("offset -3", "offset 3"),
        ("all .ifc files", r"all \*.ifc files"),
        ("234", "2*3*4"),
        ("C:_Repos", r"`C:\_Repos`"),
        ("`a b`", "`a` `b` `c`"),
        ("ab", "a b"),
        ("command- line", "command-line"),
        ("```\nx = y\n```", "```\nx = `y`\n```"),
    ],
)
def test_a_changed_symbol_or_space_is_a_difference(tmp_path, printed, approved_text):
    out = render_chapter([section("a", printed)], tmp_path / "a.pdf", "n")
    assert compare(out, [section("a", approved_text)]).differences


LONG = "project/tools/" + "corner_curtain_wall/" * 4 + "tests/test_core.py::test_it"


@renders
def test_a_wrap_in_a_string_too_long_for_the_page_is_listed_apart(tmp_path):
    assert len(LONG) > 90
    sections = [section("a", f"Run `{LONG}` now.\n\n```\npytest {LONG}\n```")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert compare(out, sections)[:2] == ([], [LONG, LONG])
    # A long string that lost a character is not excused by being long.
    assert compare(out, [section("a", sections[0].text.replace("_it", "_is"))]).differences


@renders
def test_a_space_inside_a_long_string_is_not_a_wrap(tmp_path):
    out = render_chapter([section("a", "a" * 50 + " " + "b" * 50)], tmp_path / "a.pdf", "n")
    found = compare(out, [section("a", "a" * 50 + "b" * 50)])
    if "\n" not in load_pdf(out).content.split("a" * 50)[1].split("b" * 50)[0]:
        assert found.differences and not found.wraps


@renders
def test_zero_width_characters_are_not_compared(tmp_path):
    sections = [section("a", "Use {{Pset_...\u200b....}} here.")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert compare(out, sections)[:2] == ([], [])


@renders
def test_the_script_lists_wraps_and_fails_on_a_difference(tmp_path, capsys, monkeypatch):
    build, root = script(), corpus(tmp_path / "c", {})
    lines = (root / "sections.jsonl").read_text().replace("Some words to read.", LONG)
    (root / "sections.jsonl").write_text(lines)
    build.main([str(root), "-o", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    assert f"001-walls.pdf: {LONG}" in printed and "2 strings" in printed
    assert "0 differences" in printed

    monkeypatch.setattr(build, "compare", lambda pdf, sections: Comparison(["a lost word"], [], 0))
    with pytest.raises(SystemExit) as stopped:
        build.main([str(root), "-o", str(tmp_path / "out")])
    assert stopped.value.code == 1


# --- a missing extra or library ---


def unimportable(monkeypatch, name, error):
    real = builtins.__import__

    def fake(module, *args, **kwargs):
        if module.split(".")[0] == name:
            print("a banner of the library's own")
            raise error
        return real(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake)


@pytest.mark.parametrize(
    "name, error, told",
    [
        ("weasyprint", OSError("cannot load library 'libgobject-2.0-0'"), "Pango"),
        ("weasyprint", ModuleNotFoundError("No module named 'weasyprint'"), "--extra pdf"),
        ("openpyxl", ModuleNotFoundError("No module named 'openpyxl'"), "--extra pdf"),
        ("markdown_it", ModuleNotFoundError("No module named 'markdown_it'"), "--extra pdf"),
    ],
)
def test_a_missing_extra_or_library_is_one_clear_message(
    tmp_path, monkeypatch, capsys, name, error, told
):
    build, root = script(), corpus(tmp_path / "c", {})
    unimportable(monkeypatch, name, error)
    with pytest.raises(SystemExit, match=told):
        build.main([str(root), "-o", str(tmp_path / "out")])
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "out").exists()
    with pytest.raises(MissingDependency, match=told):
        render_chapter([section("a")], tmp_path / "a.pdf", "n")


# --- a good file is never lost ---


def good_pdf(tmp_path) -> tuple[Path, bytes]:
    out = render_chapter([section("a", "old text")], tmp_path / "a.pdf", "n")
    return out, out.read_bytes()


@renders
def test_a_build_that_does_not_fit_keeps_the_previous_file(tmp_path):
    out, before = good_pdf(tmp_path)
    wide = f"| A | B |\n| --- | --- |\n| {'x' * 150} | {'y' * 150} |"
    with pytest.raises(ValueError, match="a.pdf: text runs off the page"):
        render_chapter([section("a", wide)], out, "n")
    assert out.read_bytes() == before and list(tmp_path.iterdir()) == [out]


@renders
def test_an_interrupted_build_keeps_the_previous_file(tmp_path, monkeypatch):
    out, before = good_pdf(tmp_path)

    def interrupted(self, target, **kwargs):
        Path(target).write_bytes(b"%PDF half")
        raise KeyboardInterrupt

    monkeypatch.setattr(weasyprint.HTML, "write_pdf", interrupted)
    with pytest.raises(KeyboardInterrupt):
        render_chapter([section("a", "new text")], out, "n")
    assert out.read_bytes() == before and list(tmp_path.iterdir()) == [out]


def locked(monkeypatch, times: int) -> None:
    """As on Windows while a viewer has the target open: the first `times` replaces fail."""
    real, calls = os.replace, []

    def replace(source, target):
        calls.append(target)
        if len(calls) <= times:
            raise PermissionError(13, "Access is denied")
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)


@renders
def test_a_briefly_locked_file_is_replaced_after_trying_again(tmp_path, monkeypatch):
    out, _ = good_pdf(tmp_path)
    locked(monkeypatch, 3)
    render_chapter([section("a", "new text")], out, "n")
    assert "new text" in load_pdf(out).content


@renders
def test_a_file_that_stays_locked_is_reported_and_kept(tmp_path, monkeypatch):
    build, root, papers = script(), corpus(tmp_path / "c", {}), tmp_path / "out"
    build.main([str(root), "-o", str(papers)])
    before = (papers / "001-walls.pdf").read_bytes()
    monkeypatch.setattr(files, "REPLACE_WAIT_S", 0.05)
    locked(monkeypatch, 10**9)
    with pytest.raises(OutputLocked, match="001-walls.pdf.*open"):
        render_chapter([section("a", "new")], papers / "001-walls.pdf", "n")
    with pytest.raises(SystemExit, match="001-walls.pdf.*open"):
        build.main([str(root), "-o", str(papers)])
    assert (papers / "001-walls.pdf").read_bytes() == before
    assert not list(papers.glob("*.partial"))


@pytest.mark.parametrize("value", [0, False, "FALSE", "0"])
def test_a_zero_or_false_call_is_unknown_and_blank_is_no_call(tmp_path, value):
    with pytest.raises(ValueError, match="unknown call"):
        read_author_calls(workbook(tmp_path / "r.xlsx", {TABS[2]: [(value, "a")]}))
    blank = workbook(tmp_path / "b.xlsx", {TABS[2]: [("  ", "a"), (None, "b")]})
    assert read_author_calls(blank) == {"a": "", "b": ""}


@renders
def test_a_file_glob_inside_bold_keeps_its_asterisk(tmp_path):
    table = "| Label | What |\n| --- | --- |\n| **Associate Bonsai with *.ifc files** | (*.blend) |"
    sections = [section("a", table)]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    text = " ".join(load_pdf(out).content.split())
    assert "Associate Bonsai with *.ifc files (*.blend)" in text
    assert compare(out, sections)[:2] == ([], [])


@renders
def test_the_padding_of_a_code_span_is_markdown_and_not_text(tmp_path):
    sections = [section("a", "Add it with ` + `. Then `` ` `` alone.")]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert compare(out, sections)[:2] == ([], [])


# --- CommonMark by default, and every other reading listed for a person to check ---


def read_back(tmp_path, text) -> tuple[str, list]:
    sections = [section("a", text)]
    out = render_chapter(sections, tmp_path / "a.pdf", "n")
    assert compare(out, sections).differences == []
    return " ".join(load_pdf(out).content.split()), by_eye(sections)


@renders
@pytest.mark.parametrize(
    "text, printed",
    [
        ("**Wall**s", "Walls"),
        ("**IFC**4 schema", "IFC4 schema"),
        ("a non**destructive** edit", "a nondestructive edit"),
        ("*Pset*s", "Psets"),
        ("The **IfcTask**s list", "The IfcTasks list"),
        ("a \\* b", "a * b"),
        ("`folder\\*.txt` and `2*3*4`", "folder\\*.txt and 2*3*4"),
        ("```\nC:\\x\\*.ifc __init__\n```", "C:\\x\\*.ifc __init__"),
        ("Open C:\\Users\\me\\model.ifc", "Open C:\\Users\\me\\model.ifc"),
    ],
)
def test_commonmark_is_followed_with_nothing_to_check(tmp_path, text, printed):
    found, places = read_back(tmp_path, text)
    assert found.endswith(f" a {printed}") and places == []


@renders
@pytest.mark.parametrize(
    "text, printed, listed",
    [
        # A backslash that CommonMark removes from a path that no rule here knows.
        (
            r"Run C:\Program Files\Blender\*.exe now",
            r"Run C:\Program Files\Blender*.exe now",
            [r"Files\Blender\*.exe"],
        ),
        (r"%USERPROFILE%\My Docs\*.ifc", r"%USERPROFILE%\My Docs*.ifc", [r"Docs\*.ifc"]),
        (r"folder\*.txt", "folder*.txt", [r"folder\*.txt"]),
        (r"It reads Saved\* now", "It reads Saved* now", [r"Saved\*"]),
        ("in C:\\Program Files\\\nand on", "in C:\\Program Files and on", ["Files\\"]),
        # The exceptions.
        (r"C:\_Repos\x", r"C:\_Repos\x", [r"C:\_Repos\x"]),
        ("2*3*4", "2*3*4", ["2*3*4", "2*3*4"]),
        (
            "**Associate Bonsai with *.ifc files**",
            "Associate Bonsai with *.ifc files",
            ["*.ifc"],
        ),
        ("Its __init__ method", "Its __init__ method", ["__init__"]),
    ],
)
def test_an_exception_or_a_removed_backslash_is_listed(tmp_path, text, printed, listed):
    found, places = read_back(tmp_path, text)
    assert found.endswith(f" a {printed}") and places == listed


@renders
def test_a_literal_asterisk_where_commonmark_emphasises_is_a_difference(tmp_path):
    out = render_chapter([section("a", r"\*\*Wall\*\*s")], tmp_path / "a.pdf", "n")
    assert compare(out, [section("a", "**Wall**s")]).differences


@renders
def test_the_script_prints_what_to_check_and_counts_zero_width_characters(tmp_path, capsys):
    build, root = script(), corpus(tmp_path / "c", {})
    lines = (root / "sections.jsonl").read_text()
    (root / "sections.jsonl").write_text(
        lines.replace("Some words to read.", "Saved\\\\* and x\\u200by")
    )
    build.main([str(root), "-o", str(tmp_path / "out")])
    printed = capsys.readouterr().out
    assert "Check by eye: 2 places" in printed and r"001-walls.pdf: Saved\*" in printed
    assert "2 zero-width characters" in printed and "0 differences" in printed


# --- the loader keeps every character as printed ---

PRINTED = [
    "A panel of 40² and 13⅓ modules.",
    "Supply 10 m³/h of air with less CO₂.",
    "A 5″ pipe, and so on…",
]


@renders
def test_superscripts_fractions_and_marks_are_loaded_as_printed(tmp_path):
    text = "\n\n".join([*PRINTED, "An oﬃce ﬁgure and a ﬂoor."])
    text += "\n\n" + "\n\n".join(["Filler line of text."] * 60) + "\n\n### Area in m²\n\nLast 40²."
    out = render_chapter([section("a", text)], tmp_path / "a.pdf", "n")
    document = load_pdf(out)
    for line in PRINTED:
        assert line in document.content
    assert "An office figure and a floor." in document.content

    starts = document.metadata["page_starts"]
    assert len(starts) > 1
    assert document.content[starts[-1] :].endswith("Area in m²\n\nLast 40².")
    headings = {title: at for at, _, title in find_headings(out, document)}
    at = headings["Area in m²"]
    assert document.content[at : at + len("Area in m²")] == "Area in m²"


@renders
@pytest.mark.parametrize(
    "printed, approved_text",
    [("402", "40²"), ("131⁄3", "13⅓"), ("m3", "m³"), ("CO2", "CO₂"), ("and...", "and…")],
)
def test_a_folded_character_is_a_difference(tmp_path, printed, approved_text):
    out = render_chapter([section("a", printed)], tmp_path / "a.pdf", "n")
    assert compare(out, [section("a", approved_text)]).differences


def test_reader_text_drops_the_marks_and_keeps_the_layout():
    markdown = (
        "Set **one** `value` of 40².\nStill the same line.\n\nNext e\u0301\u200b.\n\n"
        "- First\n    1. `Inner`\n- ```\n  code *here*\n  ```\n\n"
        "| Pen | Use |\n| --- | --- |\n| **thin** | a \\| b |\n| thick | |\n"
    )
    assert reader_text(markdown) == (
        "Set one value of 40².\nStill the same line.\n\nNext é.\n\n"
        "• First\n    1. Inner\n•   code *here*\n\n"
        "Pen\tUse\nthin\ta | b\nthick\t"
    )
