"""Turn the approved sections of the book into one PDF per chapter.

The PDFs are read back by `mp4.load`, so what matters is the text that comes out of them: every
word, in reading order, and nothing that is not book text. Page headers, hyphenation and ligatures
are all off for that reason, and the only thing added to a page is its number, which the loader
drops again. `compare` checks the result word for word.

Rendering needs the `pdf` extra. Its imports are inside the functions, so that the rest of the
package works without it, and `require_pdf_extra` says what to install when one of them fails.
"""

from __future__ import annotations

import contextlib
import difflib
import hashlib
import html
import io
import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import pymupdf

from . import files
from .curate import Review, Section, Verdict, _slug, apply_review
from .load import load_pdf, normalize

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
ul { list-style-type: disc; }
/* A line wrapped at a hyphen or slash is read back with a space in the middle of the word. */
.word { white-space: nowrap; }
blockquote { border-left: 2pt solid #888; margin-left: 0; padding-left: 8pt; }
"""


class MissingDependency(RuntimeError):
    """Something that building the PDFs needs is not installed."""


class OutputLocked(RuntimeError):
    """A file that was to be replaced is held open by something else."""


def require_pdf_extra() -> None:
    """Import what a build needs, so that a lack of it is reported before anything is written."""
    banner = io.StringIO()  # WeasyPrint prints advice of its own before it raises
    try:
        with contextlib.redirect_stdout(banner):
            import markdown_it  # noqa: F401
            import openpyxl  # noqa: F401
            import weasyprint  # noqa: F401
    except ImportError as error:
        raise MissingDependency(
            f"Building the PDFs needs the `pdf` extra: run `uv sync --extra pdf`. ({error})"
        ) from error
    except OSError as error:
        raise MissingDependency(
            "WeasyPrint cannot load its system libraries. Install Pango and the DejaVu fonts "
            "(Debian, Ubuntu or WSL: `sudo apt install libpango-1.0-0 libpangoft2-1.0-0 "
            f"fonts-dejavu`). Windows does not ship Pango, so build under WSL there. ({error})"
        ) from error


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
                # `0` and `FALSE` are values that someone typed, not an empty cell.
                raw, ident = (
                    "" if v is None else str(v).strip() for v in (row[call_at], row[id_at])
                )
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


class Corpus(NamedTuple):
    sections: list[Section]
    agent: dict[str, Review]
    author: dict[str, str]
    workbook: Path


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _workbook(folder: Path) -> Path:
    # Excel keeps a `~$name.xlsx` lock file beside a workbook that is open.
    found = [p for p in sorted((folder / "review").glob("*.xlsx")) if not p.name.startswith("~$")]
    if len(found) != 1:
        raise ValueError(f"{len(found)} workbooks in {folder / 'review'}: name one with --review")
    return found[0]


def read_corpus(folder: Path, workbook: Path | None = None) -> Corpus:
    """A curated corpus folder: its sections, the agents' verdicts and the author's calls."""
    sections = [Section.model_validate(row) for row in _json_lines(folder / "sections.jsonl")]
    agent = {
        row.pop("id"): Review.model_validate(row)
        for row in _json_lines(folder / "agent-verdicts.jsonl")
    }
    workbook = workbook or _workbook(folder)
    calls = read_author_calls(workbook)
    check_author_calls(sections, calls)
    return Corpus(sections, agent, calls, workbook)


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


# CommonMark decides what a backslash or an asterisk means, with three exceptions for this book.
# The check below shares them, so a wrong one would show no difference: every place where one is
# used, and every backslash removed from something that may be a path, is listed for a person.
#
# A word that starts like a Windows path: its backslashes separate folders and escape nothing.
WINDOWS_PATH = re.compile(r"""[("'\[*_]*(?:[A-Za-z]:\\|\\\\|%\w+%\\|\.{1,2}\\)""")
# An asterisk between two digits is a product, and one that starts *.ifc is a file pattern.
ASTERISKS_AS_TEXT = re.compile(r"""(?<=\d)\*(?=\d)|(?<![^\s("'/])\*(?=\.\w)""")
# The third, `__name__` never being bold, is in `_markdown`.
ESCAPABLE = frozenset("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _word_at(text: str, at: int) -> str:
    """The run of characters without spaces that holds `text[at]`."""
    start = at
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    return text[start:].split(maxsplit=1)[0]


def _note(state, word: str) -> None:
    state.env.setdefault("by_eye", []).append(word)


def _backslash(state, silent: bool) -> bool:
    """Keeps the backslash of a Windows path, and notes the ones that are kept or removed."""
    if state.src[state.pos] != "\\":
        return False
    following = state.src[state.pos + 1 : state.pos + 2]
    if following != "\n" and following not in ESCAPABLE:
        return False  # an ordinary backslash in any reading
    word = _word_at(state.src, state.pos)
    kept = following != "\n" and bool(WINDOWS_PATH.match(word))
    # A removed backslash with letters or digits beside it may have separated two folders.
    if not silent and (kept or re.search(r"[^\W_]", word)):
        _note(state, word)
    if not kept:
        return False  # CommonMark's own rule removes it
    if not silent:
        # The character after it is taken too, so that `\*` cannot open emphasis.
        state.pending += "\\" + following
    state.pos += 2
    return True


def _literal_asterisks(state, silent: bool) -> bool:
    match = ASTERISKS_AS_TEXT.match(state.src, state.pos)
    if not match:
        return False
    if not silent:
        state.pending += match[0]
        _note(state, _word_at(state.src, state.pos))
    state.pos = match.end()
    return True


def _markdown():
    from markdown_it import MarkdownIt

    # Raw HTML stays off: a `<name>` in the book is text to be read, not an element.
    parser = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")

    def adjust(state) -> None:
        for token in state.tokens:
            children = token.children or []
            for at, child in enumerate(children):
                # `__init__` is a name in this book, never bold.
                if child.type in ("strong_open", "strong_close") and child.markup == "__":
                    if child.type == "strong_open":
                        _note(state, f"__{children[at + 1].content}__")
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

    parser.inline.ruler.before("escape", "book_backslash", _backslash)
    parser.inline.ruler.before("emphasis", "literal_asterisks", _literal_asterisks)
    parser.core.ruler.push("book_adjustments", adjust)
    parser.add_render_rule("text", lambda r, tokens, i, o, e: _unbroken(tokens[i].content))
    parser.add_render_rule(
        "code_inline", lambda r, tokens, i, o, e: f"<code>{_unbroken(tokens[i].content)}</code>"
    )
    parser.add_render_rule("fence", code_block)
    parser.add_render_rule("code_block", code_block)
    return parser


def by_eye(sections: list[Section]) -> list[str]:
    """The strings where the renderer did not simply follow CommonMark, or removed a backslash
    that may have been part of a path. In the order they occur."""
    parser, found = _markdown(), []
    for section in sections:
        env: dict = {}
        parser.parse(section.text, env)
        found += env.get("by_eye", [])
    return found


@contextlib.contextmanager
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
    """Write one chapter's sections to `out`. The notice goes in the metadata only.

    `out` is replaced only by a finished file that fits its pages.
    """
    if not sections:
        raise ValueError(f"{out.name}: no sections to render")
    require_pdf_extra()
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
    partial = out.with_name(f"{out.name}.{os.getpid()}.partial")
    try:
        for size in PAGE_SIZES:
            # No dates are given and the identifier comes from the content: a rebuild is identical.
            with _fixed_font_dates():
                HTML(string=document).write_pdf(
                    partial,
                    stylesheets=[CSS(string=f"{STYLE}@page {{ size: {size}; }}")],
                    pdf_identifier=hashlib.sha256(document.encode()).digest()[:16],
                )
            if _fits(partial):
                break
        else:
            raise ValueError(f"{out.name}: text runs off the page even on {PAGE_SIZES[-1]}")
        try:
            files.retried(lambda: os.replace(partial, out))
        except PermissionError as error:
            raise OutputLocked(
                f"cannot replace {out}: close the program that has it open and build again"
            ) from error
    finally:
        partial.unlink(missing_ok=True)  # still there only if `out` was not replaced
    return out


# The check below works out from the Markdown itself what a reader should see, without the parser
# that the renderer uses, so that a parser reading syntax into plain text shows up. It removes
# only what is certainly syntax: anything it does not recognise stays, and is reported.

# They print nothing, and whether the extractor returns one depends on the font.
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))
FENCE_LINE = re.compile(r"^[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)?(`{3,}(?=[^`]*$)|~{3,})")
QUOTE = re.compile(r"^[ \t]*(?:>[ \t]?)+")
TABLE_RULE = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")
RULE = re.compile(r"^[ \t]*(?:([-*_])(?:[ \t]*\1){2,}|=+)[ \t]*$")
HEADING_MARK = re.compile(r"^[ \t]*#{1,6}(?:[ \t]+|$)")
BULLET = re.compile(r"^[ \t]*[-*+](?:[ \t]+|$)")
NUMBER = re.compile(r"^[ \t]*(\d{1,9}[.)])(?:[ \t]+|$)")
CODE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
EMPHASIS = [
    re.compile(r"\*\*(?=[^\s*])(.+?)(?<=\S)\*\*(?!\*)", re.DOTALL),
    re.compile(r"\*(?=[^\s*])(.+?)(?<=[^\s*])\*", re.DOTALL),
    re.compile(r"(?<!\w)_(?=[^\s_])(.+?)(?<=[^\s_])_(?!\w)", re.DOTALL),
]


def _code_content(content: str) -> str:
    """A code span's text: one space of padding on both sides belongs to the marks around it."""
    padded = content.startswith(" ") and content.endswith(" ") and content.strip()
    return content[1:-1] if padded else content


def _inline(text: str) -> str:
    """One block of prose without its code marks, escapes, emphasis marks and entities."""
    held: list[str] = []

    def hold(literal: str) -> str:
        held.append(literal)
        return f"\x00{len(held) - 1}\x00"

    text = CODE.sub(lambda m: hold(_code_content(m[2])), text)
    words = re.split(r"(\s+)", text)
    for i, word in enumerate(words):
        if WINDOWS_PATH.match(word):
            words[i] = re.sub(r"\\.?", lambda m: hold(m[0]), word)
    text = ESCAPE.sub(lambda m: hold(m[1]), "".join(words))
    text = ASTERISKS_AS_TEXT.sub(lambda m: hold(m[0]), text)
    for emphasis in EMPHASIS:
        text = emphasis.sub(r"\1", text)
    text = html.unescape(text)
    while "\x00" in text:
        text = re.sub(r"\x00(\d+)\x00", lambda m: held[int(m[1])], text)
    return text


def _cells(row: str) -> list[str]:
    cells = re.split(r"(?<!\\)\|", row.strip())
    if cells and not cells[0]:
        cells = cells[1:]
    if cells and not cells[-1]:
        cells = cells[:-1]
    return [cell.replace("\\|", "|") for cell in cells]


def _seen(markdown: str) -> str:
    """The text of this Markdown without its marks. Items, table rows and paragraphs keep lines of
    their own, with tabs between the cells of a row."""
    out: list[str] = []
    block: list[str] = []
    lines = markdown.split("\n")
    fence, quoted, table = "", False, False
    marker = ""  # of a list item whose text has not been written yet

    def write(text: str) -> None:
        nonlocal marker
        out.append(marker + text)
        marker = ""

    def flush() -> None:
        if block:
            write(_inline("\n".join(block)))
            block.clear()

    for number, line in enumerate(lines):
        if fence:
            body = QUOTE.sub("", line) if quoted else line
            closing = body.strip()
            if closing.startswith(fence) and not closing.strip(fence[0]):
                fence = ""
            else:
                write(body)
            continue
        quoted = bool(QUOTE.match(line))
        line = QUOTE.sub("", line)
        while mark := BULLET.match(line) or NUMBER.match(line):
            if RULE.match(line):
                break
            flush()
            indent = line[: len(line) - len(line.lstrip())]
            marker += f"{indent}{mark[1] if mark.re is NUMBER else '•'} "
            line = line[mark.end() :]
        if opened := FENCE_LINE.match(line):
            flush()
            fence, table = opened[1], False
            continue
        if not line.strip():
            flush()
            table = False
            if not marker:
                out.append("")
            continue
        following = QUOTE.sub("", lines[number + 1]) if number + 1 < len(lines) else ""
        if not table and "|" in line and "|" in following and TABLE_RULE.match(following):
            flush()
            table = True
        if table and "|" in line:
            if not TABLE_RULE.match(line):
                write("\t".join(_inline(cell).strip() for cell in _cells(line)))
            continue
        table = False
        if RULE.match(line):
            flush()
        elif mark := HEADING_MARK.match(line):
            flush()
            write(_inline(re.sub(r"[ \t]+#+[ \t]*$", "", line[mark.end() :])))
        else:
            block.append(re.sub(r"\\$", "", line))  # a trailing backslash only breaks the line
    flush()
    if marker:
        write("")
    return "\n".join(out)


def _as_loaded(text: str) -> str:
    """Normalised as the loader does it, and without the characters that print nothing."""
    return normalize(text).translate(ZERO_WIDTH)


def reader_text(markdown: str) -> str:
    """What a reader of the built PDF sees of this Markdown, laid out in lines.

    Its words are the ones that `mp4.load` finds in the PDF. The spaces between them may differ,
    so compare with whitespace collapsed.
    """
    return _as_loaded(_seen(markdown)).strip("\n")


class Comparison(NamedTuple):
    differences: list[str]  # text lost, added or changed
    wraps: list[str]  # strings too long for the page, read back whole but for a line break
    zero_width: int  # characters of the approved text that are left out of the comparison


def _zero_width(text: str) -> int:
    return sum(ord(character) in ZERO_WIDTH for character in text)


def _wraps(expected: list[str], found: list[tuple[str, str]]) -> list[str] | None:
    """The expected strings that wrapping alone accounts for, or None if it does not.

    `found` holds (the space before it, token). A wrap is a line break, so a space on the same
    line does not count, and only a string longer than the renderer keeps whole may have one.
    """
    wrapped, at = [], 0
    for token in expected:
        if at >= len(found):
            return None
        read = found[at][1]
        at += 1
        broken = False
        while len(read) < len(token) and at < len(found) and "\n" in found[at][0]:
            read += found[at][1]
            at += 1
            broken = True
        if read != token or (broken and len(token) <= LONGEST_UNBROKEN):
            return None
        if broken:
            wrapped.append(token)
    return wrapped if at == len(found) else None


def compare(pdf: Path, sections: list[Section]) -> Comparison:
    """How the text read back from a chapter's PDF differs from the approved text."""
    expected = _as_loaded(sections[0].chapter).split()
    zero_width = _zero_width(sections[0].chapter)
    owner = [sections[0].id] * len(expected)
    for section, headings in zip(sections, _headings(sections), strict=True):
        titles = [title for _, title in headings]
        zero_width += sum(_zero_width(text) for text in [*titles, _seen(section.text)])
        tokens = [t for title in titles for t in _as_loaded(title).split()]
        tokens += reader_text(section.text).split()
        expected += tokens
        owner += [section.id] * len(tokens)
    content = load_pdf(pdf).content.translate(ZERO_WIDTH)
    spaced = re.findall(r"(\s*)(\S+)", content)
    found = [token for _, token in spaced]

    result = Comparison([], [], zero_width)
    matcher = difflib.SequenceMatcher(None, expected, found, autojunk=False)
    for tag, i, j, k, m in matcher.get_opcodes():
        if tag == "equal":
            continue
        wrapped = _wraps(expected[i:j], spaced[k:m])
        if wrapped is None:
            result.differences.append(
                f"{owner[min(i, len(owner) - 1)]}: expected {' '.join(expected[i:j][:12])!r}, "
                f"read {' '.join(found[k:m][:12])!r}"
            )
        else:
            result.wraps.extend(wrapped)
    return result
