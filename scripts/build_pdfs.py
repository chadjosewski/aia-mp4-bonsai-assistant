"""Build one PDF per chapter from a curated corpus folder, and check the text of each.

The folder holds sections.jsonl, summary.json, agent-verdicts.jsonl and review/*.xlsx.
Needs the `pdf` extra.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pymupdf

from mp4 import files
from mp4.curate import Review, Section
from mp4.render import (
    AUTHOR,
    MissingDependency,
    OutputLocked,
    approved,
    by_eye,
    chapter_files,
    check_author_calls,
    compare,
    read_author_calls,
    render_chapter,
    require_pdf_extra,
)

NOTICE = """# Notice

These PDFs are made from *Bonsai for Blender: In Practice* by {author},
https://github.com/chadjosewski/bonsai-book, version {version}, commit `{commit}`.

**Licences.** The book's text is licensed CC BY-NC-SA 4.0. Its code samples, and the
Reference's settings tables that quote Bonsai's source, are GPL-3.0-or-later. These PDFs are a derivative of
the book and carry the same licences.

**Changes made.** The published pages are cut into sections and cleaned to plain text: images,
videos, reading lists and link targets are removed, hotkeys are written out, included snippets
are filled in, and code listings over 40 lines are replaced by a note. Sections are left out by
review. The rest are laid out with one PDF for each chapter, Reference page or appendix.
"""


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _workbook(corpus: Path) -> Path:
    # Excel keeps a `~$name.xlsx` lock file beside a workbook that is open.
    found = [p for p in sorted((corpus / "review").glob("*.xlsx")) if not p.name.startswith("~$")]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} workbooks in {corpus / 'review'}: name one with --review")
    return found[0]


def _remove(old: Path) -> None:
    try:
        files.retried(old.unlink)
    except PermissionError as error:
        raise OutputLocked(
            f"cannot remove {old}: close the program that has it open and build again"
        ) from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    parser.add_argument("--review", type=Path, help="the review workbook")
    parser.add_argument("--only", help="file numbers to build, such as 018,034")
    args = parser.parse_args(argv)
    try:
        require_pdf_extra()
        _build(args)
    except (MissingDependency, OutputLocked) as error:
        raise SystemExit(str(error)) from None


def _build(args: argparse.Namespace) -> None:
    started = time.perf_counter()

    sections = [Section.model_validate(row) for row in _lines(args.corpus / "sections.jsonl")]
    agent = {
        row.pop("id"): Review.model_validate(row)
        for row in _lines(args.corpus / "agent-verdicts.jsonl")
    }
    workbook = args.review or _workbook(args.corpus)
    calls = read_author_calls(workbook)
    check_author_calls(sections, calls)
    chosen = approved(sections, agent, calls)
    summary = json.loads((args.corpus / "summary.json").read_text(encoding="utf-8"))
    notice = NOTICE.format(author=AUTHOR, version=summary["edition"], commit=summary["commit"])

    planned = chapter_files(sections, chosen)
    numbers = {name[:3] for name, _ in planned}
    only = {n.strip().zfill(3) for n in args.only.split(",")} if args.only else numbers
    if unknown := sorted(only - numbers):
        raise SystemExit(f"no chapter is numbered {', '.join(unknown)}")
    print(
        f"{workbook.name}: {sum(bool(c) for c in calls.values())} calls by the author. "
        f"{len(chosen)} of {len(sections)} sections approved."
    )

    # Only a folder that this script has written to is cleared of files it no longer makes.
    ours = (args.out / "NOTICE.md").is_file()
    args.out.mkdir(parents=True, exist_ok=True)
    written, empty, differences, wraps, pages = set(), [], [], [], 0
    to_check, zero_width = [], 0
    for name, group in planned:
        if name[:3] not in only:
            continue
        if not group:
            empty.append(name)
            continue
        path = render_chapter(group, args.out / name, notice)
        written.add(name)
        found = compare(path, group)
        differences += [f"{name}: {d}" for d in found.differences]
        wraps += [f"{name}: {string}" for string in found.wraps]
        zero_width += found.zero_width
        to_check += [f"{name}: {string}" for string in by_eye(group)]
        with pymupdf.open(path) as pdf:
            pages += len(pdf)
    if ours:
        for old in args.out.glob("[0-9][0-9][0-9]-*.pdf"):
            if old.name[:3] in only and old.name not in written:
                _remove(old)
                print(f"removed {old.name}, which this build does not make")
    (args.out / "NOTICE.md").write_text(notice, encoding="utf-8", newline="\n")

    for name in empty:
        print(f"no approved section, so no file: {name}")
    print(f"{len(written)} files, {pages} pages in {time.perf_counter() - started:.0f} s")
    print(f"{len(wraps)} strings too long for the page are wrapped (not counted as differences)")
    for wrap in wraps:
        print(f"  {wrap}")
    print(
        f"Check by eye: {len(to_check)} places (an exception to CommonMark, or a removed backslash)"
    )
    for place in to_check:
        print(f"  {place}")
    print(f"{zero_width} zero-width characters in the approved text are not compared")
    print(f"{len(differences)} differences between the approved text and the text read back")
    for difference in differences:
        print(f"  {difference}")
    if differences:
        sys.exit(1)


if __name__ == "__main__":
    main()
