"""Cut the published book into sections that a person can review one at a time.

The book is an MkDocs site, so "published" means "listed in the nav". Each section is
cleaned to plain Markdown that stands on its own, and gets a draft verdict. Nothing is
dropped on the rule's word: an excluded section stays in the output with its reason, so
that a reviewer can overrule it.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

ContentType = Literal["procedure", "concept", "reference", "troubleshooting", "excluded"]
Verdict = Literal["keep", "exclude"]

MIN_WORDS = 25
MAX_CODE_LINES = 40
# A longer chapter section is judged part by part, at its `###` headings.
SPLIT_OVER_WORDS = 1500

# Listings the pages include from the example-files repository, which is not part of the
# book's source. Any other include that cannot be found is a mistake and stops the run.
EXTERNAL_LISTINGS = frozenset(
    {
        "project/harbour/standard/pre-commit",
        "project/tools/corner_curtain_wall/bridge.py",
    }
)

INCLUDE = re.compile(r'^(\s*)--8<--\s+"([^"]+)"\s*$')
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
BLOCK = re.compile(r'^(\s*)(!!!|\?\?\?\+?|===\+?)\s+([^"]*?)\s*(?:"(.*)")?\s*$')
DEFINITION = re.compile(r"^(\s*):\s+(\S.*)$")
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n\s*\n).)+?)(?<!`)\1(?!`)", re.DOTALL)
HELD = re.compile(r"\x00(\d+)\x00")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# Whole elements that go with their contents. Reading lists only point at other pages.
# A "tested-on" box written in a page stays: it holds that page's own status and caveats.
DROPPED_ELEMENT = re.compile(
    r'<div class="reading-list"[^>]*>.*?</div>'
    r"|<(video|figure|iframe)\b[^>]*>.*?</\1>",
    re.DOTALL,
)
WRAPPER_TAG = re.compile(
    r"</?(?:a|b|br|details|div|em|i|img|kbd|p|source|span|strong|sub|summary|sup|u)\b[^<>]*>"
)
IMAGE = re.compile(r"!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\((?:[^()]|\([^()]*\))*\)(?:\{[^}\n]*\})?")
LINK = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()]|\([^()]*\))*\)(?:\{[^}\n]*\})?")
ATTRIBUTES = re.compile(r"[ \t]*\{\s*(?:[#.:]|[\w-]+=)[^{}\n]*\}")
HOTKEY = re.compile(r'\+\+((?:[\w-]+|"[^"\n]*")(?:\+(?:[\w-]+|"[^"\n]*"))*)\+\+')
# Link labels stay marked until the draft verdict is made, which needs to tell them apart.
LABEL = re.compile("\x01([^\x01\x02]*)\x02")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
SHEET_CODE = re.compile(r"^(?:\d{2,4}-)?[A-Z]{1,4}-?\d{2,4}\b")


class Section(BaseModel):
    id: str
    page: str
    volume: str
    part: str
    chapter: str
    title: str
    heading_path: list[str]
    kind: Literal["chapter", "reference", "appendix"]
    content_type: ContentType
    text: str
    words: int
    verdict: Verdict
    reason: str


class Review(BaseModel):
    verdict: Verdict
    reason: str
    content_type: ContentType
    flag: str = ""
    note: str = ""


class _ConfigLoader(yaml.SafeLoader):
    """Reads mkdocs.yml, whose custom tags (!ENV, !!python/name) say nothing about the nav."""


_ConfigLoader.add_multi_constructor("", lambda loader, suffix, node: None)


def read_config(book: Path) -> dict:
    return yaml.load((Path(book) / "mkdocs.yml").read_text(encoding="utf-8"), _ConfigLoader)


def edition(book: Path) -> str:
    return f"v{read_config(book)['extra']['edition']['version']}"


def _walk(node, labels: tuple[str, ...]):
    """Yield (section labels, page) for every page under a nav node."""
    if isinstance(node, str):
        if node.endswith(".md") and "://" not in node:
            yield labels, node
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item, labels)
    else:
        for label, child in node.items():
            # A label on a single page is its menu title, not a level of the book.
            yield from _walk(child, labels if isinstance(child, str) else (*labels, label))


def published_pages(book: Path) -> list[str]:
    return [page for _, page in _walk(read_config(book)["nav"], ())]


def _left_out(page: str) -> bool:
    return (
        page in ("index.md", "contents.md", "appendices/index.md")
        or page.startswith("about/")
        or re.search(r"part-\d+/index\.md$", page) is not None
    )


def _snippet(book: Path, target: str, page: str) -> list[str] | None:
    """The lines an include stands for, or None for the banner, which is not book text."""
    if target == "tested-on.md":
        return None
    name, _, section = target.partition(":")
    for base in (book / "snippets", book):
        path = base / name
        if path.is_file():
            lines = path.read_text(encoding="utf-8").splitlines()
            if not section:
                return lines
            try:
                start = lines.index(f"--8<-- [start:{section}]")
                end = lines.index(f"--8<-- [end:{section}]", start)
            except ValueError:
                break
            return lines[start + 1 : end]
    if target in EXTERNAL_LISTINGS:
        return [f"[{target} is kept with the example files and is not part of this text]"]
    raise ValueError(f"{page}: unknown include {target!r}")


def _resolve_includes(book: Path, lines: list[str], page: str) -> list[str]:
    out = []
    for line in lines:
        match = INCLUDE.match(line)
        if not match:
            out.append(line)
            continue
        indent, target = match.groups()
        included = _snippet(book, target, page)
        if included is not None:
            out += [indent + x for x in _resolve_includes(book, included, page)]
    return out


def _closes(line: str, fence: str) -> bool:
    match = FENCE.match(line)
    return bool(
        match and match[1][0] == fence[0] and len(match[1]) >= len(fence) and not match[2].strip()
    )


def _indented_body(lines: list[str], start: int, indent: int) -> tuple[list[str], int]:
    """The lines from `start` that are blank or indented under a container, dedented."""
    end = start
    while end < len(lines) and (
        not lines[end].strip() or lines[end].startswith(" " * (indent + 4))
    ):
        end += 1
    pad = " " * indent
    return [pad + x[indent + 4 :] if x.strip() else "" for x in lines[start:end]], end


def _flatten(lines: list[str]) -> list[str]:
    """Turn admonitions, folded boxes, tabs and definition lists into plain Markdown.

    Their syntax is indentation-based, so left alone their bodies would read as code.
    """
    out: list[str] = []
    fence = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if fence:
            out.append(line)
            if _closes(line, fence):
                fence = ""
            continue
        if opened := FENCE.match(line):
            fence = opened[1]
            out.append(line)
        elif block := BLOCK.match(line):
            indent, _, kind, title = block.groups()
            body, i = _indented_body(lines, i, len(indent))
            if title is None:
                title = kind.split()[0].capitalize() if kind else ""
            out += ["", f"{indent}**{title}**", ""] if title else [""]
            out += _flatten(body)
        elif (definition := DEFINITION.match(line)) and out and out[-1].strip():
            term = out.pop().strip()
            if not term.startswith("**"):
                term = f"**{term}**"
            indent = definition[1]
            body, i = _indented_body(lines, i, len(indent))
            out += [indent + term, "", indent + definition[2], *_flatten(body)]
        else:
            out.append(line)
    return out


def _hotkey(match: re.Match, key_map: dict[str, str]) -> str:
    keys = []
    for key in match[1].split("+"):
        if key.startswith('"'):
            keys.append(key.strip('"'))
        else:
            keys.append(key_map.get(key) or " ".join(w.capitalize() for w in key.split("-")))
    return "+".join(keys)


def _clean_prose(text: str, key_map: dict[str, str]) -> str:
    held: list[str] = []

    def hold(match: re.Match) -> str:
        held.append(match[0])
        return f"\x00{len(held) - 1}\x00"

    # Code spans are what the reader types, so nothing below may rewrite their inside.
    text = CODE_SPAN.sub(hold, text)
    text = COMMENT.sub("", text)
    text = DROPPED_ELEMENT.sub("", text)
    text = WRAPPER_TAG.sub("", text)
    text = IMAGE.sub("", text)
    text = LINK.sub(lambda m: f"\x01{m[1]}\x02" if m[1] else "", text)
    text = ATTRIBUTES.sub("", text)
    text = HOTKEY.sub(lambda m: _hotkey(m, key_map), text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return HELD.sub(lambda m: held[int(m[1])], text)


def _clean(lines: list[str], key_map: dict[str, str], page: str) -> list[tuple[bool, str]]:
    """The page as (is code, text) chunks, so that headings are only looked for in prose."""
    chunks: list[tuple[bool, str]] = []
    prose: list[str] = []
    code: list[str] = []
    fence = ""

    def flush_prose() -> None:
        if prose:
            chunks.append((False, _clean_prose("\n".join(prose), key_map)))
            prose.clear()

    for line in lines:
        if not fence:
            if opened := FENCE.match(line):
                flush_prose()
                fence = opened[1]
                code = [line]
            else:
                prose.append(line)
            continue
        code.append(line)
        if _closes(line, fence):
            fence = ""
            body = len(code) - 2
            # The indentation stays, so that a listing inside a list step remains part of it.
            if body > MAX_CODE_LINES:
                indent = code[0][: len(code[0]) - len(code[0].lstrip())]
                prose.append(f"{indent}[code listing of {body} lines omitted]")
            else:
                chunks.append((True, "\n".join(code)))
    if fence:
        raise ValueError(f"{page}: unclosed code fence")
    flush_prose()
    return chunks


def _plain(heading: str) -> str:
    """A heading as a title: without link marks, code ticks or bold."""
    return LABEL.sub(r"\1", heading).replace("`", "").replace("**", "").strip()


def _split(chunks: list[tuple[bool, str]], levels: range) -> tuple[str, list]:
    """The page title and its (heading path, lines) pieces, cut at headings of `levels`."""
    title = ""
    path: list[tuple[int, str]] = []
    pieces: list[tuple[list[str], list[str]]] = [([], [])]
    for is_code, text in chunks:
        if is_code:
            pieces[-1][1].append(text)
            continue
        for line in text.split("\n"):
            heading = HEADING.match(line)
            if heading and len(heading[1]) == 1 and not title:
                title = _plain(heading[2])
            elif heading and len(heading[1]) in levels:
                level = len(heading[1])
                path = [p for p in path if p[0] < level] + [(level, _plain(heading[2]))]
                pieces.append(([name for _, name in path], []))
            else:
                pieces[-1][1].append(line)
    return title, pieces


def _split_long(headings: list[str], marked: str) -> list[tuple[list[str], str]]:
    """A long section as its opening and its `###` parts; a shorter one as it is."""
    if _count_words(LABEL.sub(r"\1", marked)) <= SPLIT_OVER_WORDS:
        return [(headings, marked)]
    parts: list[tuple[list[str], list[str]]] = [(headings, [])]
    fence = ""
    for line in marked.split("\n"):
        if fence:
            if _closes(line, fence):
                fence = ""
        elif opened := FENCE.match(line):
            fence = opened[1]
        elif (heading := HEADING.match(line)) and len(heading[1]) == 3:
            parts.append(([*headings, _plain(heading[2])], []))
            continue
        parts[-1][1].append(line)
    return [(path, "\n".join(body).strip("\n")) for path, body in parts]


def _count_words(text: str) -> int:
    """Words as a reader counts them: table rules and list markers are not words."""
    return sum(any(c.isalnum() for c in token) for token in text.split())


def _is_register(text: str) -> bool:
    """Whether most sub-headings are sheet numbers, as in an index to a drawing set."""
    subheadings = [_plain(m[1]) for m in re.finditer(r"(?m)^#{3,6}\s+(.*)$", text)]
    coded = sum(bool(SHEET_CODE.match(h)) for h in subheadings)
    return coded * 2 > len(subheadings)


def _exclusion(titles: list[str], marked: str, kind: str) -> str:
    """Why the rule would leave a section out, or an empty string.

    `titles` are the headings the section sits under: a part of a checkpoint is one too.
    """
    for title in titles:
        if match := re.match(r"(checkpoint|next|summary)$", title.lower()):
            return match[1]
    if kind == "appendix" and _is_register(marked):
        return "register of sheets"
    if LABEL.search(marked) and _count_words(LABEL.sub("", marked)) < 5:
        return "only links"
    if _count_words(LABEL.sub(r"\1", marked)) < MIN_WORDS:
        return "under 25 words"
    return ""


def _content_type(titles: list[str], text: str, kind: str) -> ContentType:
    names = [title.lower() for title in titles]
    problems = r"(common problems|troubleshooting|what can go wrong|when .*(wrong|shows))"
    if any(re.match(problems, name) for name in names):
        return "troubleshooting"
    if kind != "chapter" or any(name.endswith("in full") for name in names):
        return "reference"
    if any(name.startswith("concepts") for name in names):
        return "concept"
    prose = re.sub(r"(?ms)^\s*(```|~~~).*?^\s*\1", "", text)
    return "procedure" if re.search(r"(?m)^\s*\d+\.\s", prose) else "concept"


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-") or "section"


def _curate_page(
    book: Path, page: str, labels: tuple[str, ...], version: str, key_map: dict[str, str]
) -> list[Section]:
    path = book / "docs" / page
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = _resolve_includes(book, FRONT_MATTER.sub("", text, count=1).split("\n"), page)
    kind = {"reference": "reference", "appendices": "appendix"}.get(page.split("/")[0], "chapter")
    levels = range(2, 5) if kind == "reference" else range(2, 3)
    chapter, pieces = _split(_clean(_flatten(lines), key_map, page), levels)

    volume = labels[0] if labels else ""
    part = labels[1] if len(labels) > 1 else volume
    if part[:1].isdigit():
        part = f"Part {part}"

    sections = []
    used: Counter = Counter()

    def unique(anchor: str) -> str:
        # Merged chapters repeat headings; the site tells their anchors apart by number.
        used[anchor] += 1
        return f"{anchor}-{used[anchor]}" if used[anchor] > 1 else anchor

    for headings, body in pieces:
        marked = re.sub(r"\n{3,}", "\n\n", "\n".join(body)).strip("\n")
        if not marked.strip():
            continue
        headings = headings or ["Introduction"]
        anchor = unique(_slug(" ".join(headings)))
        parts = _split_long(headings, marked) if kind == "chapter" else [(headings, marked)]
        for path, part_text in parts:
            if not part_text.strip():
                continue
            own = anchor if path == headings else unique(f"{anchor}/{_slug(path[-1])}")
            # A panel's parent headings say where it is, not what kind of section it is.
            titles = path if kind == "chapter" else path[-1:]
            clean = LABEL.sub(r"\1", part_text)
            reason = _exclusion(titles, part_text, kind)
            sections.append(
                Section(
                    id=f"{version}/{page.removesuffix('.md')}/{own}",
                    page=page,
                    volume=volume,
                    part=part,
                    chapter=chapter,
                    title=path[-1],
                    heading_path=[chapter, *path],
                    kind=kind,
                    content_type="excluded" if reason else _content_type(titles, clean, kind),
                    text=clean,
                    words=_count_words(clean),
                    verdict="exclude" if reason else "keep",
                    reason=reason or "default",
                )
            )
    return sections


def curate(book: Path) -> list[Section]:
    book = Path(book)
    config = read_config(book)
    version = edition(book)
    key_map = {}
    for extension in config.get("markdown_extensions", []):
        if isinstance(extension, dict) and "pymdownx.keys" in extension:
            key_map = extension["pymdownx.keys"].get("key_map", {})

    sections: list[Section] = []
    seen: set[str] = set()
    for labels, page in _walk(config["nav"], ()):
        if not (book / "docs" / page).is_file():
            raise FileNotFoundError(f"nav page does not exist: {page}")
        if _left_out(page):
            continue
        for section in _curate_page(book, page, labels, version, key_map):
            if section.id in seen:
                raise ValueError(f"{page}: duplicate section id {section.id}")
            seen.add(section.id)
            sections.append(section)
    return sections


def apply_review(sections: list[Section], reviews: dict[str, Review]) -> list[Section]:
    unknown = sorted(set(reviews) - {s.id for s in sections})
    if unknown:
        raise ValueError(f"reviews of unknown sections: {', '.join(unknown[:5])}")
    return [
        s.model_copy(update=reviews[s.id].model_dump(include={"verdict", "reason", "content_type"}))
        if s.id in reviews
        else s
        for s in sections
    ]


def _tally(sections: list[Section], key: str) -> dict[str, dict[str, int]]:
    counts: Counter = Counter()
    words: Counter = Counter()
    for section in sections:
        counts[getattr(section, key)] += 1
        words[getattr(section, key)] += section.words
    return {name: {"sections": n, "words": words[name]} for name, n in counts.items()}


def summarize(book: Path, sections: list[Section], commit: str) -> dict:
    left_out = [page for page in published_pages(book) if _left_out(page)]
    return {
        "edition": edition(book),
        "commit": commit,
        "sections": len(sections),
        "words": sum(s.words for s in sections),
        **{
            f"by_{key}": _tally(sections, key)
            for key in ("kind", "part", "content_type", "verdict", "reason")
        },
        "pages_left_out_count": len(left_out),
        "pages_left_out": left_out,
    }


def batches(sections: list[Section], size: int = 14_000) -> list[list[Section]]:
    """Sections in book order, grouped to about `size` words.

    A page is kept in one group when it fits in one; a longer page is cut between sections.
    """
    pages: list[list[Section]] = []
    for section in sections:
        if pages and pages[-1][0].page == section.page:
            pages[-1].append(section)
        else:
            pages.append([section])

    groups: list[list[Section]] = [[]]
    used = 0
    for page in pages:
        total = sum(s.words for s in page)
        for unit in [page] if total <= size else [[s] for s in page]:
            words = sum(s.words for s in unit)
            if groups[-1] and used + words > size:
                groups.append([])
                used = 0
            groups[-1] += unit
            used += words
    return [g for g in groups if g]


def render_batch(sections: list[Section]) -> str:
    """One batch as Markdown. The comment markers cannot occur in cleaned prose."""
    return "\n".join(
        f"<!-- section {s.id} -->\n"
        f"- Heading path: {' › '.join(s.heading_path)}\n"
        f"- Draft content type: {s.content_type}\n"
        f"- Draft verdict: {s.verdict} ({s.reason})\n\n"
        f"{s.text}\n\n"
        "<!-- end section -->\n"
        for s in sections
    )
