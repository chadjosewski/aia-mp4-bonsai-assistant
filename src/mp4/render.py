"""Turn the approved sections of the book into one PDF per chapter.

The PDFs are read back by `mp4.load`, so what matters is the text that comes out of them: every
word, in reading order, and nothing that is not book text. Page furniture, hyphenation and
ligatures are all off for that reason. `compare` checks the result word for word.

Rendering needs the `pdf` extra. Its imports are inside the functions, so that the rest of the
package works without it.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import os
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pymupdf

from .curate import Review, Section, Verdict, _slug, apply_review
from .load import load_pdf

AUTHOR = "Chad Josewski and contributors"
TABS = ("1 Look at these first", "2 Left out", "3 Kept")
CALLS: dict[str, Verdict | str] = {"keep": "keep", "leave out": "exclude", "": ""}

# Heading sizes are the ones `load.find_headings` reads levels from: bold, and 19 pt or more for
# level 1, 13.5 for level 2, 12 for level 3. Anything smaller is body text.
# The loader drops a number that ends a page. With a page number there, it drops that and not a
# figure from a table that happens to come last.
STYLE = """
@page { margin: 20mm; @bottom-center { content: counter(page); font-size: 9pt; } }
body { font-family: 'DejaVu Serif', serif; font-size: 10.5pt; line-height: 1.4;
       hyphens: manual; font-variant-ligatures: none; }
h1, h2, h3 { font-weight: bold; break-after: avoid; }
h1 { font-size: 20pt; margin-top: 0; }
h2 { font-size: 14pt; }
h3 { font-size: 12.2pt; }
h4, h5, h6 { font-size: 11pt; break-after: avoid; }
h1 code, h2 code, h3 code, h4 code { font-size: inherit; }
code, pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; }
pre { white-space: pre-wrap; overflow-wrap: break-word; background: #f4f4f4; padding: 4pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 6pt 0; }
th, td { border: 0.5pt solid #999; padding: 3pt 4pt; vertical-align: top; text-align: left;
         overflow-wrap: break-word; }
/* A header repeated on each page, or a row cut in two, would put words out of order. */
thead { display: table-row-group; }
tr { break-inside: avoid; }
/* Markers drawn outside the text are read back away from their items. */
ol, ul { list-style-position: inside; padding-left: 16pt; }
/* A line wrapped at a hyphen or slash is read back with a space in the middle of the word. */
.word { white-space: nowrap; }
blockquote { border-left: 2pt solid #888; margin-left: 0; padding-left: 8pt; }
"""


def approved(
    sections: list[Section], agent: dict[str, Review], author: dict[str, str]
) -> list[Section]:
    """The sections to publish. The author's call beats the agents', theirs the draft's."""
    reviewed = apply_review(sections, agent)
    _refuse_unknown(sections, author)
    return [
        s.model_copy(update={"verdict": "keep"})
        for s in reviewed
        if (author.get(s.id) or s.verdict) == "keep"
    ]


def _refuse_unknown(sections: list[Section], calls: dict[str, str]) -> None:
    if unknown := sorted(set(calls) - {s.id for s in sections}):
        raise ValueError(f"the workbook names unknown sections: {', '.join(unknown[:5])}")


def check_author_calls(sections: list[Section], calls: dict[str, str]) -> None:
    """A workbook that does not list exactly these sections belongs to another curation run."""
    _refuse_unknown(sections, calls)
    if missing := [s.id for s in sections if s.id not in calls]:
        raise ValueError(f"{len(missing)} sections are in no tab: {', '.join(missing[:5])}")


def read_author_calls(xlsx: Path) -> dict[str, str]:
    """Every section id in the review workbook, with "keep", "exclude" or "" for no call."""
    from openpyxl import load_workbook

    book = load_workbook(xlsx, read_only=True, data_only=True)
    calls: dict[str, str] = {}
    try:
        for tab in TABS:
            if tab not in book.sheetnames:
                raise ValueError(f"{xlsx.name}: no tab named {tab!r}")
            rows = book[tab].iter_rows(values_only=True)
            header = list(next(rows, ()))
            if missing := [c for c in ("Your call", "ID") if c not in header]:
                raise ValueError(f"{xlsx.name}: tab {tab!r} has no column {missing[0]!r}")
            call_at, id_at = header.index("Your call"), header.index("ID")
            for row in rows:
                raw = str(row[call_at] or "").strip()
                ident = str(row[id_at] or "").strip()
                if not ident:
                    if raw:
                        raise ValueError(f"{xlsx.name}: {tab!r} has the call {raw!r} with no ID")
                    continue
                if raw.lower() not in CALLS:
                    raise ValueError(f"{xlsx.name}: unknown call {raw!r} for {ident}")
                if ident in calls:
                    raise ValueError(f"{xlsx.name}: {ident} is listed twice")
                calls[ident] = CALLS[raw.lower()]
    finally:
        book.close()
    return calls


def chapter_files(
    sections: list[Section], chosen: list[Section]
) -> list[tuple[str, list[Section]]]:
    """(file name, chosen sections) for every page of the book, in book order.

    Numbered over all pages, so that a chapter keeps its name whatever else is left out.
    """
    keep = {s.id for s in chosen}
    pages: dict[str, list[Section]] = {}
    for section in sections:
        pages.setdefault(section.page, []).append(section)
    by_id = {s.id: s for s in chosen}
    return [
        (
            f"{number:03d}-{_slug(re.sub(r'^[0-9]+[.] ', '', group[0].chapter))}.pdf",
            [by_id[s.id] for s in group if s.id in keep],
        )
        for number, group in enumerate(pages.values(), 1)
    ]


def _headings(sections: list[Section]) -> list[list[tuple[int, str]]]:
    """The (level, title) headings to print before each section.

    A section's parents are printed when they change, even if their own text was left out.
    Level 3 headings with nothing between them are written as one, because the reader would
    otherwise join them without a separator.
    """
    out = []
    previous: list[str] = []
    for section in sections:
        path = section.heading_path[1:]
        shared = 0
        while shared < min(len(path) - 1, len(previous)) and path[shared] == previous[shared]:
            shared += 1
        previous = path
        headings = [(2, path[0])] if shared == 0 else []
        if deeper := path[max(shared, 1) :]:
            headings.append((3, " › ".join(deeper)))
        out.append(headings)
    return out


# Tried in turn until nothing runs off the page: a few tables of long identifiers need more width.
PAGE_SIZES = ("A4", "A4 landscape", "A3 landscape")


# Longer than this, a path or an address has to be allowed to wrap, or no page would hold it.
LONGEST_UNBROKEN = 90


def _unbroken(text: str) -> str:
    """`text` as HTML in which a word with punctuation in it cannot be wrapped."""
    parts = []
    for part in re.split(r"(\s+)", text):
        escaped = html.escape(part)
        punctuated = re.search(r"\w", part) and re.search(r"[^\w\s]", part)
        if punctuated and len(part) <= LONGEST_UNBROKEN:
            escaped = f'<span class="word">{escaped}</span>'
        parts.append(escaped)
    return "".join(parts)


def _markdown():
    from markdown_it import MarkdownIt

    # Raw HTML stays off: a `<name>` in the book is text to be read, not an element.
    parser = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")

    def adjust(state) -> None:
        for token in state.tokens:
            for child in token.children or []:
                # `__init__` is a name in this book, never bold.
                if child.type in ("strong_open", "strong_close") and child.markup == "__":
                    child.type, child.content = "text", "__"
            # WeasyPrint ignores `start`, which would renumber steps that follow a note.
            if token.type == "ordered_list_open" and token.attrGet("start") is not None:
                token.attrSet(
                    "style", f"counter-reset: list-item {int(token.attrGet('start')) - 1}"
                )
            # `#` and `##` belong to the chapter and section titles.
            if token.type in ("heading_open", "heading_close") and token.tag in ("h1", "h2"):
                token.tag = "h3"

    def code_block(renderer, tokens, index, options, env) -> str:
        return f"<pre><code>{_unbroken(tokens[index].content)}</code></pre>\n"

    parser.core.ruler.push("book_adjustments", adjust)
    parser.add_render_rule("text", lambda r, tokens, i, o, e: _unbroken(tokens[i].content))
    parser.add_render_rule(
        "code_inline", lambda r, tokens, i, o, e: f"<code>{_unbroken(tokens[i].content)}</code>"
    )
    parser.add_render_rule("fence", code_block)
    parser.add_render_rule("code_block", code_block)
    return parser


@contextmanager
def _fixed_font_dates() -> Iterator[None]:
    """The fonts embedded in a PDF are cut down by fontTools, which stamps them with the time."""
    before = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    try:
        yield
    finally:
        if before is None:
            del os.environ["SOURCE_DATE_EPOCH"]
        else:
            os.environ["SOURCE_DATE_EPOCH"] = before


def _fits(pdf: Path) -> bool:
    """Whether every word is inside its page. flags=0 includes the words outside it."""
    with pymupdf.open(pdf) as document:
        return all(
            word[2] <= page.rect.width and word[3] <= page.rect.height
            for page in document
            for word in page.get_text("words", flags=0)
        )


def render_chapter(sections: list[Section], out: Path, notice: str) -> Path:
    """Write one chapter's sections to `out`. The notice goes in the metadata only."""
    if not sections:
        raise ValueError(f"{out.name}: no sections to render")
    from weasyprint import CSS, HTML

    markdown = _markdown()
    chapter = html.escape(sections[0].chapter)
    body = [f"<h1>{_unbroken(sections[0].chapter)}</h1>"]
    for section, headings in zip(sections, _headings(sections), strict=True):
        body += [f"<h{level}>{_unbroken(title)}</h{level}>" for level, title in headings]
        body.append(markdown.render(section.text))
    document = (
        f'<html lang="en"><head><meta charset="utf-8"><title>{chapter}</title>'
        f'<meta name="author" content="{html.escape(AUTHOR)}">'
        f'<meta name="description" content="{html.escape(notice)}">'
        f"</head><body>{''.join(body)}</body></html>"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    for size in PAGE_SIZES:
        # No dates are given and the identifier comes from the content: a rebuild is identical.
        with _fixed_font_dates():
            HTML(string=document).write_pdf(
                out,
                stylesheets=[CSS(string=f"{STYLE}@page {{ size: {size}; }}")],
                pdf_identifier=hashlib.sha256(document.encode()).digest()[:16],
            )
        if _fits(out):
            break
    else:
        out.unlink()
        raise ValueError(f"{out.name}: text runs off the page even on {PAGE_SIZES[-1]}")
    return out


def _words(text: str) -> list[str]:
    # Emphasis and code marks are dropped from both sides, so that `IfcTask`s is one word.
    text = html.unescape(unicodedata.normalize("NFKC", text))
    return re.findall(r"\w+", text.replace("`", "").replace("*", ""))


def _source_text(markdown: str) -> str:
    """The Markdown without its fence lines, whose language names are not printed."""
    return re.sub(r"(?m)^[ \t>]*(```|~~~).*$", "", markdown)


def compare(pdf: Path, sections: list[Section]) -> list[str]:
    """Where the words read back from a chapter's PDF differ from the approved text.

    It reads the Markdown itself rather than the renderer's HTML, so that a fault in the
    conversion shows up too.
    """
    expected = _words(sections[0].chapter)
    owner = [sections[0].id] * len(expected)
    for section, headings in zip(sections, _headings(sections), strict=True):
        words = [w for _, title in headings for w in _words(title)]
        words += _words(_source_text(section.text))
        expected += words
        owner += [section.id] * len(words)
    found = _words(load_pdf(pdf).content)

    matcher = difflib.SequenceMatcher(None, expected, found, autojunk=False)
    return [
        f"{owner[min(i, len(owner) - 1)]}: expected {' '.join(expected[i:j][:12])!r}, "
        f"read {' '.join(found[k:m][:12])!r}"
        for tag, i, j, k, m in matcher.get_opcodes()
        if tag != "equal"
    ]
