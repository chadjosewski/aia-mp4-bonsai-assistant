import importlib.util
import json
import textwrap
from pathlib import Path

import pytest

from mp4.curate import (
    Review,
    apply_review,
    batches,
    curate,
    published_pages,
    summarize,
)

LONG = "Select the wall and check that its storey, class and type are what the brief asks for. " * 2

MKDOCS = """\
site_name: Test
extra:
  edition:
    version: "9.0.0"
plugins:
  - search: !ENV [SEARCH, true]
markdown_extensions:
  - pymdownx.emoji:
      emoji_generator: !!python/name:material.extensions.emoji.to_svg
  - pymdownx.keys:
      key_map:
        numpad-7: "Numpad 7"
        numpad-slash: "Numpad /"
nav:
- Home:
  - index.md
  - This edition: about/edition.md
- Contents: contents.md
- Foundations:
  - 1 · First steps:
    - v1-part-01/index.md
    - v1-part-01/001.md
- Reference:
  - reference/index.md
  - reference/panels.md
- Appendices:
  - appendices/index.md
  - appendices/sheets.md
"""


def make_book(root: Path, chapter: str = "", reference: str = "", appendix: str = "") -> Path:
    files = {
        "mkdocs.yml": MKDOCS,
        "snippets/tested-on.md": "<div class='tested-on'>Tested on something</div>\n",
        "snippets/reference/panels.md": (
            "--8<-- [start:wall]\n| Button | Tooltip |\n| --- | --- |\n"
            "| **Add** | Adds a wall |\n--8<-- [end:wall]\n"
        ),
        "docs/index.md": "# Home\n",
        "docs/contents.md": "# Contents\n",
        "docs/about/edition.md": "# Edition\n",
        "docs/v1-part-01/index.md": "# Part 1\n",
        "docs/part-1-old/001.md": '# Old\n\n## Never read\n\n--8<-- "nothing.md"\n',
        "docs/v1-part-01/001.md": "---\ntier: core\n---\n\n# 1. Walls\n\n"
        + textwrap.dedent(chapter),
        "docs/reference/index.md": "# Reference\n\n" + LONG + "\n",
        "docs/reference/panels.md": "# Panels\n\n" + textwrap.dedent(reference),
        "docs/appendices/index.md": "# Appendices\n",
        "docs/appendices/sheets.md": "# Sheets\n\n" + textwrap.dedent(appendix),
    }
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def by_title(sections):
    return {s.title: s for s in sections}


def test_only_published_pages_in_nav_order(tmp_path):
    book = make_book(tmp_path, chapter=f"## Draw\n\n{LONG}\n")
    assert published_pages(book)[:4] == [
        "index.md",
        "about/edition.md",
        "contents.md",
        "v1-part-01/index.md",
    ]
    sections = curate(book)
    assert [s.page for s in sections] == ["v1-part-01/001.md", "reference/index.md"]
    chapter = sections[0]
    assert chapter.id == "v9.0.0/v1-part-01/001/draw"
    assert (chapter.volume, chapter.part) == ("Foundations", "Part 1 · First steps")
    assert chapter.heading_path == ["1. Walls", "Draw"]
    assert chapter.kind == "chapter"
    assert sections[1].kind == "reference"


def test_a_nav_page_that_does_not_exist_is_refused(tmp_path):
    book = make_book(tmp_path)
    (book / "docs/reference/panels.md").unlink()
    with pytest.raises(FileNotFoundError, match="reference/panels.md"):
        curate(book)


def test_includes_are_resolved_and_unknown_ones_refused(tmp_path):
    reference = f"""\
    ## Wall

    {LONG}

    ??? info "Buttons and settings"

        --8<-- "reference/panels.md:wall"
    """
    book = make_book(
        tmp_path, chapter=f'--8<-- "tested-on.md"\n\n## Draw\n\n{LONG}\n', reference=reference
    )
    sections = curate(book)
    assert not any("Tested on" in s.text for s in sections)
    wall = by_title(sections)["Wall"]
    assert "**Buttons and settings**\n\n| Button | Tooltip |" in wall.text
    assert "| **Add** | Adds a wall |" in wall.text

    make_book(tmp_path, chapter='## Draw\n\n--8<-- "reference/panels.md:roof"\n')
    with pytest.raises(ValueError, match="v1-part-01/001.md"):
        curate(tmp_path)


def test_markup_is_cleaned_and_wording_kept(tmp_path):
    listing = "\n".join(f"x = {i}" for i in range(41))
    chapter = (
        "Look at one wall.\n\n<!-- end interface task -->\n\n"
        '<div class="tested-on" markdown>\n**Tested on** 1.0\n</div>\n\n'
        "## Draw { #draw }\n\n"
        "Press ++shift+a++ then ++numpad-7++ and read [the `a.ifc` file](../x.md#y){ .md-button }.\n\n"
        '![A [panel]](images/a.png){ width="612" }\n\n'
        "<video controls><source src='a.mp4'></video>\n"
        '<div class="keep-together" markdown>\n\nKept inside a wrapper.\n\n</div>\n'
        '<div class="reading-list" markdown>\n\n- [Next chapter](002.md)\n\n</div>\n'
        "<!-- a comment\nover two lines -->\n\n"
        '!!! warning "Save first"\n    A copy is safer.\n\n'
        "!!! tip\n    Zoom in.\n\n"
        "The corner flickers.\n:   Two walls overlap.\n\n"
        '=== "Windows"\n\n    ```powershell\n    dir <name> ++a++\n    ```\n\n'
        f"```python\n{listing}\n```\n\n"
        "Keep `<name>` and `[a](b)` as typed.\n"
    )
    text = by_title(curate(make_book(tmp_path, chapter=chapter)))["Draw"].text
    assert "Press Shift+A then Numpad 7 and read the `a.ifc` file." in text
    assert "Kept inside a wrapper." in text
    assert "**Save first**\n\nA copy is safer." in text
    assert "**Tip**\n\nZoom in." in text
    assert "**The corner flickers.**\n\nTwo walls overlap." in text
    assert "**Windows**\n\n```powershell\ndir <name> ++a++\n```" in text
    assert "[code listing of 41 lines omitted]" in text
    assert "Keep `<name>` and `[a](b)` as typed." in text
    for gone in ("![", "<video", "<div", "<!--", "Next chapter", "x = 3", "{ "):
        assert gone not in text


def test_only_the_included_banner_is_dropped(tmp_path):
    chapter = (
        f'## Draw\n\n--8<-- "tested-on.md"\n\n{LONG}\n\n'
        '<div class="tested-on" markdown>\n**Status** Announced, not released.\n</div>\n\n'
        '<div class="tested-on" markdown>\n**Tested on** 1.0, by script only.\n</div>\n'
    )
    text = by_title(curate(make_book(tmp_path, chapter=chapter)))["Draw"].text
    assert "Tested on something" not in text
    assert "**Status** Announced, not released." in text
    assert "**Tested on** 1.0, by script only." in text
    assert "<div" not in text


def test_numpad_keys_are_named_by_the_books_key_map(tmp_path):
    chapter = f"## Draw\n\nPress ++numpad-slash++ or ++ctrl+numpad-7++. {LONG}\n"
    text = by_title(curate(make_book(tmp_path, chapter=chapter)))["Draw"].text
    assert "Press Numpad / or Ctrl+Numpad 7." in text


def test_code_in_a_numbered_step_stays_in_the_step(tmp_path):
    long_listing = "".join(f"    x = {i}\n" for i in range(41))
    chapter = (
        f"## Draw\n\n1. {LONG}\n\n    ```\n    git status\n      indented\n    ```\n\n"
        f"2. Then this.\n\n    ```python\n{long_listing}    ```\n\n3. Done.\n"
    )
    text = by_title(curate(make_book(tmp_path, chapter=chapter)))["Draw"].text
    assert "\n\n    ```\n    git status\n      indented\n    ```\n\n2. Then this." in text
    assert "\n\n    [code listing of 41 lines omitted]\n\n3. Done." in text


def test_an_unclosed_code_fence_is_refused(tmp_path):
    book = make_book(tmp_path, chapter=f"## Draw\n\n{LONG}\n\n```text\nnever closed\n")
    with pytest.raises(ValueError, match="v1-part-01/001.md: unclosed code fence"):
        curate(book)


def test_a_listing_absent_from_the_source_is_noted(tmp_path):
    missing = "project/harbour/standard/pre-commit"
    chapter = f'## Draw\n\n{LONG}\n\n```sh\n--8<-- "{missing}"\n```\n'
    text = by_title(curate(make_book(tmp_path, chapter=chapter)))["Draw"].text
    assert f"```sh\n[{missing} is kept with the example files and is not part of this text]" in text


def test_a_long_chapter_section_is_split_at_its_subheadings(tmp_path):
    words = "word " * 800
    short = "word " * 400
    chapter = (
        f"## Long part\n\n{LONG}\n\n### First step\n\n{words}\n\n"
        f"```text\n### not a heading\n```\n\n#### Detail\n\n{LONG}\n\n"
        f"### First step\n\n{words}\n\n### Checkpoint\n\n{LONG}\n\n"
        f"## Short part\n\n{short}\n\n### Kept inside\n\n{short}\n\n"
        f"## Common problems\n\n### Walls\n\n{words}\n\n### Doors\n\n{words}\n\n"
        f"## No subheadings\n\n{words}{words}\n"
    )
    reference = f"## Panel\n\n{words}{words}\n"
    sections = curate(make_book(tmp_path, chapter=chapter, reference=reference))
    base = "v9.0.0/v1-part-01/001/"
    assert [s.id.removeprefix(base) for s in sections if s.page == "v1-part-01/001.md"] == [
        "long-part",
        "long-part/first-step",
        "long-part/first-step-2",
        "long-part/checkpoint",
        "short-part",
        "common-problems/walls",
        "common-problems/doors",
        "no-subheadings",
    ]
    found = {s.id.removeprefix(base): s for s in sections}
    first = found["long-part/first-step"]
    assert first.title == "First step"
    assert first.heading_path == ["1. Walls", "Long part", "First step"]
    assert "### not a heading" in first.text and "#### Detail" in first.text
    assert found["long-part"].text == LONG.strip()
    assert "### Kept inside" in found["short-part"].text
    assert found["long-part/checkpoint"].reason == "checkpoint"
    assert found["common-problems/doors"].content_type == "troubleshooting"


def test_a_heading_inside_code_is_not_a_heading(tmp_path):
    chapter = f"## Draw\n\n{LONG}\n\n```text\n## not a heading\n```\n"
    sections = curate(make_book(tmp_path, chapter=chapter))
    assert [s.title for s in sections if s.kind == "chapter"] == ["Draw"]
    assert "## not a heading" in sections[0].text


def test_reference_is_cut_at_every_panel_heading(tmp_path):
    reference = f"""\
    ## Tab

    ### Panel

    {LONG}

    #### Nested

    {LONG}

    ## Other

    ### Panel

    {LONG}
    """
    sections = [
        s
        for s in curate(make_book(tmp_path, reference=reference))
        if s.page == "reference/panels.md"
    ]
    assert [s.heading_path for s in sections] == [
        ["Panels", "Tab", "Panel"],
        ["Panels", "Tab", "Panel", "Nested"],
        ["Panels", "Other", "Panel"],
    ]
    assert [s.id for s in sections] == [
        "v9.0.0/reference/panels/tab-panel",
        "v9.0.0/reference/panels/tab-panel-nested",
        "v9.0.0/reference/panels/other-panel",
    ]
    assert {s.content_type for s in sections} == {"reference"}


def test_excluded_sections_are_kept_with_a_reason(tmp_path):
    links = " ".join(f"[the chapter about walls number {i}](a.md)" for i in range(8))
    chapter = (
        f"## Draw\n\n1. {LONG}\n\n## Common problems\n\n{LONG}\n\n## Checkpoint\n\n{LONG}\n\n"
        f"## Next\n\n{LONG}\n\n## Summary\n\n{LONG}\n\n## The next week\n\n{LONG}\n\n"
        f"## Short\n\nToo short.\n\n## Links\n\n{links}\n"
    )
    sheets = "".join(f"### A-10{i} Plan\n\n{LONG}\n\n" for i in range(3))
    found = by_title(
        curate(make_book(tmp_path, chapter=chapter, appendix=f"## Architecture\n\n{sheets}"))
    )
    verdicts = {t: (s.verdict, s.reason, s.content_type) for t, s in found.items()}
    assert verdicts["Draw"] == ("keep", "default", "procedure")
    assert verdicts["Common problems"] == ("keep", "default", "troubleshooting")
    for title in ("Checkpoint", "Next", "Summary"):
        assert verdicts[title] == ("exclude", title.lower(), "excluded")
    assert verdicts["The next week"][0] == "keep"
    assert verdicts["Short"] == ("exclude", "under 25 words", "excluded")
    assert verdicts["Links"] == ("exclude", "only links", "excluded")
    assert verdicts["Architecture"] == ("exclude", "register of sheets", "excluded")
    assert found["Short"].text == "Too short."


def test_line_numbered_sheets_are_a_register_and_accents_survive_in_ids(tmp_path):
    lines = "".join(f"### 400-PG-100{i}-C1-N\n\n{LONG}\n\n" for i in range(3))
    appendix = f"## Isometrics\n\n{lines}## The café\n\n{LONG}\n"
    found = by_title(curate(make_book(tmp_path, appendix=appendix)))
    assert found["Isometrics"].reason == "register of sheets"
    assert found["The café"].id == "v9.0.0/appendices/sheets/the-cafe"


def test_text_before_the_first_heading_is_an_introduction(tmp_path):
    book = make_book(tmp_path, chapter=f"<!-- note -->\n\n## Draw\n\n{LONG}\n")
    assert "Introduction" not in [s.title for s in curate(book) if s.kind == "chapter"]
    book = make_book(tmp_path, chapter=f"{LONG}\n\n## Draw\n\n{LONG}\n")
    assert curate(book)[0].id == "v9.0.0/v1-part-01/001/introduction"


def test_ids_are_stable_unique_and_a_collision_is_refused(tmp_path):
    repeated = (
        f"## Draw\n\n{LONG}\n\n## Common problems\n\n{LONG}\n\n## Common problems\n\n{LONG}\n"
    )
    book = make_book(tmp_path, chapter=repeated)
    first = [s.id for s in curate(book) if s.kind == "chapter"]
    # A repeated heading is numbered, as the website numbers its anchor.
    assert first[1:] == [
        "v9.0.0/v1-part-01/001/common-problems",
        "v9.0.0/v1-part-01/001/common-problems-2",
    ]
    assert first == [s.id for s in curate(book) if s.kind == "chapter"]
    config = book / "mkdocs.yml"
    listed = "    - v1-part-01/001.md\n"
    config.write_text(
        config.read_text(encoding="utf-8").replace(listed, listed * 2), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="v1-part-01/001.md"):
        curate(book)


def test_apply_review_overrules_a_draft_and_refuses_an_unknown_id(tmp_path):
    sections = curate(make_book(tmp_path, chapter="## Short\n\nToo short.\n"))
    review = Review(verdict="keep", reason="states a rule", content_type="concept")
    after = apply_review(sections, {sections[0].id: review})
    assert (after[0].verdict, after[0].reason, after[0].content_type) == (
        "keep",
        "states a rule",
        "concept",
    )
    assert sections[0].verdict == "exclude"  # the draft is left as it was
    assert after[1] == sections[1]
    with pytest.raises(ValueError, match="nowhere"):
        apply_review(sections, {"nowhere": review})


def test_batches_hold_every_section_once_and_keep_chapters_whole(tmp_path):
    chapter = "".join(f"## Step {i}\n\n{LONG}\n\n" for i in range(3))
    reference = "".join(f"## Panel {i}\n\n{LONG}\n\n" for i in range(3))
    sections = curate(make_book(tmp_path, chapter=chapter, reference=reference))
    size = sum(s.words for s in sections[:3]) + 5
    groups = batches(sections, size)
    assert [s.id for g in groups for s in g] == [s.id for s in sections]
    assert [s.page for s in groups[0]] == ["v1-part-01/001.md"] * 3
    assert all(sum(s.words for s in g) <= size for g in groups)


def test_summary_counts_and_lists_the_pages_left_out(tmp_path):
    book = make_book(tmp_path, chapter=f"## Draw\n\n{LONG}\n\n## Short\n\nNo.\n")
    summary = summarize(book, curate(book), "abc")
    assert (summary["edition"], summary["commit"]) == ("v9.0.0", "abc")
    assert summary["sections"] == 3
    assert summary["by_verdict"]["exclude"] == {"sections": 1, "words": 1}
    assert summary["by_reason"]["under 25 words"]["sections"] == 1
    assert summary["pages_left_out"] == [
        "index.md",
        "about/edition.md",
        "contents.md",
        "v1-part-01/index.md",
        "appendices/index.md",
    ]


def test_script_writes_sections_summary_and_batches(tmp_path, monkeypatch):
    path = Path(__file__).parents[1] / "scripts" / "curate.py"
    spec = importlib.util.spec_from_file_location("curate_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    book = make_book(tmp_path / "book", chapter=f"## Draw\n\n{LONG}\n")
    out, review = tmp_path / "out", tmp_path / "review"
    script.main([str(book), "-o", str(out), "--batches", str(review), "--commit", "abc"])
    lines = (out / "sections.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["commit"] == "abc"
    batch = (review / "batch-01.md").read_text(encoding="utf-8")
    assert all(batch.count(f"<!-- section {i} -->") == 1 for i in ids)
    assert "Heading path: 1. Walls › Draw" in batch
    assert "Draft verdict: keep (default)" in batch
