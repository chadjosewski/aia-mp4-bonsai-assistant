import hashlib
from pathlib import Path

import pymupdf
import pytest

from mp4.corpus import split_book
from mp4.load import PdfError, load_pdf, normalize

Line = tuple[str, float]  # text, font size; sizes of 12 pt and up are set in bold


def make_pdf(path: Path, pages: list[list[Line]]) -> Path:
    with pymupdf.open() as doc:
        for lines in pages:
            page, y = doc.new_page(), 72
            for text, size in lines:
                page.insert_text(
                    (72, y), text, fontsize=size, fontname="hebo" if size > 11 else "helv"
                )
                y += size * 3
        doc.save(path)
    return path


def test_two_pages_keep_text_and_offsets(tmp_path):
    path = make_pdf(
        tmp_path / "two.pdf",
        [[("Walls have types.", 11), ("1", 9)], [("Slabs have layers.", 11), ("2", 9)]],
    )
    doc = load_pdf(path)
    assert doc.content == "Walls have types.\n\nSlabs have layers."
    assert doc.metadata["page_starts"] == [0, 19]
    assert doc.metadata["page_count"] == 2
    assert doc.metadata["source"] == "two.pdf"
    assert doc.metadata["title"] == "two"
    assert doc.metadata["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_blank_page_still_counts(tmp_path):
    path = make_pdf(tmp_path / "gap.pdf", [[("One", 11)], [], [("Three", 11)]])
    doc = load_pdf(path)
    starts = doc.metadata["page_starts"]
    assert len(starts) == 3
    assert doc.content[starts[2] :] == "Three"


def test_paragraphs_are_separated_by_a_blank_line(tmp_path):
    path = make_pdf(tmp_path / "p.pdf", [[("First paragraph.", 11), ("Second paragraph.", 11)]])
    assert load_pdf(path).content == "First paragraph.\n\nSecond paragraph."


def test_a_number_ending_a_sentence_is_kept(tmp_path):
    path = make_pdf(tmp_path / "n.pdf", [[("Bonsai runs on Blender 4", 11)]])
    assert load_pdf(path).content == "Bonsai runs on Blender 4"


def test_same_bytes_give_the_same_id(tmp_path):
    first = make_pdf(tmp_path / "a.pdf", [[("Same text", 11)]])
    second = tmp_path / "b.pdf"
    second.write_bytes(first.read_bytes())
    assert load_pdf(first).id == load_pdf(second).id


@pytest.mark.parametrize("name", ["scan.pdf", "broken.pdf", "notes.txt", "missing.pdf"])
def test_unusable_file_is_named(tmp_path, name):
    path = tmp_path / name
    if name == "scan.pdf":
        make_pdf(path, [[]])
    elif name != "missing.pdf":
        path.write_bytes(b"this is not a PDF")
    with pytest.raises(PdfError) as err:
        load_pdf(path)
    assert err.value.source == name
    assert err.value.reason
    assert name in str(err.value)


def book(tmp_path: Path) -> Path:
    return make_pdf(
        tmp_path / "book.pdf",
        [
            [("The Book", 26), ("Licence notice.", 11)],
            [("1. Walls & slabs", 20), ("Walls have types.", 11)],
            [("Layers", 14), ("They stack.", 11)],
            [("Reference · Tools", 20), ("A tool list.", 11)],
        ],
    )


def test_split_book_cuts_at_chapter_pages(tmp_path):
    files = split_book(book(tmp_path), tmp_path / "out")
    assert [f.name for f in files] == ["01-1-walls-slabs.pdf", "02-reference-tools.pdf"]
    first, second = map(load_pdf, files)
    assert first.metadata["page_count"] == 2
    assert first.metadata["title"] == "1. Walls & slabs"
    assert "They stack." in first.content
    assert second.content == "Reference · Tools\n\nA tool list."
    assert "Licence notice." not in first.content + second.content


def test_split_book_is_repeatable(tmp_path):
    source = book(tmp_path)
    once = [f.read_bytes() for f in split_book(source, tmp_path / "once")]
    twice = [f.read_bytes() for f in split_book(source, tmp_path / "twice")]
    assert once == twice


def test_split_book_refuses_a_chapter_that_starts_mid_page(tmp_path):
    path = make_pdf(
        tmp_path / "mid.pdf",
        [[("The Book", 26)], [("Lead-in text.", 11), ("1. Walls", 20)]],
    )
    with pytest.raises(PdfError, match="1. Walls"):
        split_book(path, tmp_path / "out")


def test_only_latin_ligatures_are_folded():
    ligatures = "\ufb00 \ufb01 \ufb02 \ufb03 \ufb04 \ufb05 \ufb06"
    assert normalize(ligatures) == "ff fi fl ffi ffl st st"
    printed = "40² 13⅓ 10 m³/h CO₂ 5″ … ¾ \ufb13"
    assert normalize(printed) == printed
    assert normalize("e\u0301") == "é"  # composed, as a reader would type it
