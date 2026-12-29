"""Read a PDF into one cleaned text with page offsets, and find its headings."""

import hashlib
import re
import unicodedata
from pathlib import Path
from uuid import UUID

import pymupdf

from .schemas import Document, stable_id

PAGE_SEP = "\n\n"
# A page number printed alone on the last line. It must have its own line, so that a sentence
# ending in a number keeps it.
_FOOTER_NUM = re.compile(r"(?:^|\n)[ \t]*\d{1,4}\s*$")
HEADING_SIZES = ((19.0, 1), (13.5, 2), (12.0, 3))  # font size (pt) -> heading level

# MuPDF writes its own diagnostics to stderr; failures reach the caller as PdfError instead.
pymupdf.TOOLS.mupdf_display_errors(False)

# U+FB00 to U+FB06, the Latin ligatures: how "fi" was drawn, not what was written.
_LIGATURES = {code: unicodedata.normalize("NFKC", chr(code)) for code in range(0xFB00, 0xFB07)}


def normalize(text: str) -> str:
    """Composed characters and plain letters for ligatures; everything else as printed.

    NFKC would change meaning in text that is shown and cited: 40² would read 402.
    """
    return unicodedata.normalize("NFC", text).translate(_LIGATURES)


class PdfError(Exception):
    def __init__(self, source: str, reason: str):
        super().__init__(f"{source}: {reason}")
        self.source = source
        self.reason = reason


def document_id(data: bytes) -> UUID:
    """The id that `load_pdf` gives a file with these bytes, without reading it as a PDF."""
    return stable_id(hashlib.sha256(data).hexdigest())


def _clean(text: str) -> str:
    text = normalize(text)
    text = text.replace("\u00ad", "")  # soft hyphens
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = _FOOTER_NUM.sub("", text.rstrip())
    return text.strip()


def _page_text(page: pymupdf.Page) -> str:
    # Text blocks are joined by a blank line so that paragraph boundaries survive for chunking.
    blocks = (b[4].strip() for b in page.get_text("blocks") if b[6] == 0)
    return _clean("\n\n".join(b for b in blocks if b))


def load_pdf(path: Path) -> Document:
    """The whole PDF as one Document; every page, blank or not, has an entry in page_starts."""
    path = Path(path)
    try:
        data = path.read_bytes()
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise PdfError(path.name, "the PDF is password protected")
            texts = [_page_text(page) for page in pdf]
            title = (pdf.metadata or {}).get("title") or path.stem
    except PdfError:
        raise
    except Exception as exc:  # MuPDF raises several unrelated types for damaged files
        raise PdfError(path.name, f"cannot be read ({exc})") from exc
    if not any(texts):
        raise PdfError(path.name, "has no extractable text (a scanned PDF needs OCR first)")

    page_starts, position = [], 0
    for text in texts:
        page_starts.append(position)
        position += len(text) + len(PAGE_SEP)
    sha256 = hashlib.sha256(data).hexdigest()
    return Document(
        id=document_id(data),
        content=PAGE_SEP.join(texts),
        metadata={
            "source": path.name,
            "title": title,
            "page_count": len(texts),
            "sha256": sha256,
            "page_starts": page_starts,
        },
    )


def find_headings(path: Path, document: Document) -> list[tuple[int, int, str]]:
    """Headings as (offset in document.content, level 1-3, title), read from font sizes.

    Lines are bold and at least 12 pt: level 1 from 19 pt, level 2 from 13.5 pt, level 3 from
    12 pt. A heading that wraps over two lines is joined.
    """
    starts = document.metadata["page_starts"]
    ends = [s - len(PAGE_SEP) for s in starts[1:]] + [len(document.content)]
    out: list[tuple[int, int, str]] = []
    with pymupdf.open(path) as pdf:
        for page, start, end in zip(pdf, starts, ends, strict=True):
            page_text, cursor = document.content[start:end], 0
            pending: tuple[int, str, str] | None = None  # (level, title so far, first line)
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    raw = "".join(s["text"] for s in line["spans"])
                    text = normalize(raw).strip()
                    if not text:
                        continue
                    size = max(s["size"] for s in line["spans"])
                    bold = all("Bold" in s["font"] for s in line["spans"] if s["text"].strip())
                    level = next((lv for low, lv in HEADING_SIZES if size >= low), 0)
                    lines.append((level if bold else 0, text))
            for level, text in lines + [(0, "")]:
                if pending and level == pending[0]:
                    pending = (level, pending[1] + " " + text, pending[2])
                    continue
                if pending:
                    lv, title, first = pending
                    idx = _line_start_find(page_text, first, cursor)
                    if idx >= 0:
                        out.append((start + idx, lv, title))
                        cursor = idx + len(first)
                    pending = None
                if level:
                    pending = (level, text, text)
    return out


def _line_start_find(text: str, line: str, start: int) -> int:
    """Offset of `line` where it begins a line of `text`, at or after `start`; -1 if absent."""
    idx = text.find(line, start)
    while idx > 0 and text[idx - 1] != "\n":
        idx = text.find(line, idx + 1)
    return idx
