"""Split the book PDF into one PDF per chapter, so a citation can name a chapter and a page."""

import re
from bisect import bisect_right
from pathlib import Path

import pymupdf

from .load import PdfError, find_headings, load_pdf


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def split_book(pdf: Path, out_dir: Path) -> list[Path]:
    """Cut at the level-1 headings and write NN-slug.pdf files.

    Page 1 is the book's title page. It and anything else before the first chapter is front
    matter and is left out. Cuts fall between pages, so a chapter must open its page.
    """
    pdf, out_dir = Path(pdf), Path(out_dir)
    document = load_pdf(pdf)
    starts = document.metadata["page_starts"]
    chapters: list[tuple[int, str]] = []  # (page index, title)
    for offset, level, title in find_headings(pdf, document):
        page = bisect_right(starts, offset) - 1
        if level != 1 or page == 0:
            continue
        if offset != starts[page]:
            raise PdfError(pdf.name, f"chapter {title!r} does not start at the top of a page")
        chapters.append((page, title))
    if not chapters:
        raise PdfError(pdf.name, "has no chapter headings to split at")

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    ends = [page for page, _ in chapters[1:]] + [len(starts)]
    with pymupdf.open(pdf) as source:
        for number, ((first, title), end) in enumerate(zip(chapters, ends, strict=True), start=1):
            path = out_dir / f"{number:02d}-{_slug(title)}.pdf"
            with pymupdf.open() as part:
                part.insert_pdf(source, from_page=first, to_page=end - 1)
                part.set_metadata({"title": title})
                # No new file id: splitting the same book again must give the same bytes.
                part.save(path, garbage=4, deflate=True, no_new_id=True)
            files.append(path)
    return files
