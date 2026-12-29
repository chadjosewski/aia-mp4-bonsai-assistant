import logging
import subprocess
import sys
from bisect import bisect_right

import numpy as np
import pytest

from mp4 import chunking
from mp4.chunking import FixedChunker, RecursiveChunker, SemanticChunker, count_tokens
from mp4.embedding import HashEmbedder
from mp4.schemas import Document, stable_id


def words(text: str) -> int:
    return len(text.split())


def make_document(content: str, page_starts=(0,)) -> Document:
    return Document(
        id=stable_id(content),
        content=content,
        metadata={"source": "a.pdf", "page_starts": list(page_starts)},
    )


def build(kind: str, size=200, overlap=40, counter=words):
    if kind == "semantic":
        return SemanticChunker(HashEmbedder(), size=size, counter=counter)
    cls = {"fixed": FixedChunker, "recursive": RecursiveChunker}[kind]
    return cls(size=size, overlap=overlap, counter=counter)


KINDS = ["fixed", "recursive", "semantic"]


def sentence(n: int) -> str:
    return f"Wall number {n} has a type, a layer set and {n % 7} openings in it."


def long_document() -> Document:
    pages = [
        "\n\n".join(
            " ".join(sentence(100 * p + 10 * q + s) for s in range(6)) + f"\n\n{q}\n\nRender\n10 mm"
            for q in range(5)
        )
        for p in range(4)
    ]
    pages.append(" ".join(f"unpunctuated{i}" for i in range(500)))
    starts, position = [], 0
    for page in pages:
        starts.append(position)
        position += len(page) + 2
    return make_document("\n\n".join(pages), starts)


def assert_whole_words(content: str, chunk) -> None:
    start, end = chunk.metadata["start_char"], chunk.metadata["end_char"]
    assert start == 0 or content[start - 1].isspace()
    assert end == len(content) or content[end].isspace()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size,overlap", [(200, 40), (30, 10), (7, 0)])
def test_chunks_are_exact_capped_whole_word_slices(kind, size, overlap):
    document = long_document()
    chunks = build(kind, size, overlap).chunk(document)
    assert len(chunks) > 1
    covered = set()
    for index, chunk in enumerate(chunks):
        start, end = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert document.content[start:end] == chunk.content
        assert 0 < words(chunk.content) <= size
        assert_whole_words(document.content, chunk)
        assert chunk.metadata["page_number"] == bisect_right(
            document.metadata["page_starts"], start
        )
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["source"] == "a.pdf"
        assert chunk.metadata["document_id"] == str(document.id)
        covered.update(range(start, end))
    assert all(i in covered for i, c in enumerate(document.content) if not c.isspace())


@pytest.mark.parametrize("kind", KINDS)
def test_ids_repeat_on_a_second_run_and_are_distinct(kind):
    first = [c.id for c in build(kind).chunk(long_document())]
    assert first == [c.id for c in build(kind).chunk(long_document())]
    assert len(set(first)) == len(first)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("content", ["", "  \n\n "])
def test_an_empty_document_gives_no_chunks(kind, content):
    assert build(kind).chunk(make_document(content)) == []


@pytest.mark.parametrize("kind", KINDS)
def test_a_one_sentence_document_gives_one_chunk(kind):
    (chunk,) = build(kind).chunk(make_document("Walls have types."))
    assert chunk.content == "Walls have types."
    assert chunk.metadata["page_number"] == 1


@pytest.mark.parametrize("kind", KINDS)
def test_a_word_longer_than_the_cap_is_the_only_thing_split(kind):
    def characters(text):
        return len("".join(text.split()))

    content = "ab " + "x" * 45 + " cd"
    chunks = build(kind, size=10, overlap=0, counter=characters).chunk(make_document(content))
    assert all(characters(c.content) <= 10 for c in chunks)
    assert "".join("".join(c.content.split()) for c in chunks) == "".join(content.split())


def test_fixed_neighbours_share_the_overlap():
    content = " ".join(f"w{i}" for i in range(25))
    chunks = FixedChunker(size=10, overlap=4, counter=words).chunk(make_document(content))
    assert [c.content.split()[0] for c in chunks] == ["w0", "w6", "w12", "w18"]
    assert chunks[-1].content.split()[-1] == "w24"


@pytest.mark.parametrize("cls", [FixedChunker, RecursiveChunker])
def test_overlap_must_be_smaller_than_size(cls):
    with pytest.raises(ValueError):
        cls(size=10, overlap=10)


@pytest.mark.parametrize("separator", ["\n\n", "\n", " "])
def test_recursive_prefers_a_break_over_mid_paragraph(separator):
    first = "alpha beta gamma delta epsilon zeta."
    second = "one two three four five six."
    document = make_document(first + separator + second)
    chunks = RecursiveChunker(size=10, overlap=0, counter=words).chunk(document)
    assert [c.content for c in chunks] == [first, second]


def test_recursive_prefers_a_paragraph_break_to_a_later_sentence_end():
    document = make_document("a b c d.\n\ne f g. h i j k.")
    chunks = RecursiveChunker(size=8, overlap=0, counter=words).chunk(document)
    assert [c.content for c in chunks] == ["a b c d.", "e f g. h i j k."]


def test_recursive_keeps_short_cells_with_their_neighbours():
    content = "The settings are listed below.\n\n1\n\nRender\n10 mm\n\n2\n\nCut\n5 mm"
    (chunk,) = RecursiveChunker(counter=words).chunk(make_document(content))
    assert chunk.content == content


def test_recursive_overlap_repeats_whole_pieces():
    document = make_document("a b c d.\n\ne f.\n\ng h i j.")
    chunks = RecursiveChunker(size=6, overlap=2, counter=words).chunk(document)
    assert [c.content for c in chunks] == ["a b c d.\n\ne f.", "e f.\n\ng h i j."]


WALLS = [
    "A wall type holds the wall layers.",
    "Each wall layer of the wall type has a thickness.",
    "Change the wall type and every wall layer updates.",
]
COSTS = [
    "Cost schedules price items using quantity rates.",
    "Quantity rates in cost schedules price every item.",
    "Export cost schedules with their quantity rates.",
]


def test_semantic_cuts_between_unrelated_topics():
    document = make_document(" ".join(WALLS + COSTS))
    chunks = SemanticChunker(HashEmbedder(), counter=words, min_size=0).chunk(document)
    assert [c.content for c in chunks] == [" ".join(WALLS), " ".join(COSTS)]


def topics(min_size: int, size: int = 200, parts=(WALLS, COSTS)) -> list[str]:
    document = make_document(" ".join(s for part in parts for s in part))
    chunker = SemanticChunker(HashEmbedder(), size=size, counter=words, min_size=min_size)
    return [c.content for c in chunker.chunk(document)]


def test_semantic_ignores_a_breakpoint_until_the_chunk_holds_the_minimum():
    assert topics(min_size=words(" ".join(WALLS)) + 1) == [" ".join(WALLS + COSTS)]


def test_semantic_closes_at_a_breakpoint_once_the_minimum_is_held():
    walls, costs = " ".join(WALLS), " ".join(COSTS)
    assert topics(min_size=min(words(walls), words(costs))) == [walls, costs]


def test_semantic_cap_wins_over_the_minimum():
    chunks = topics(min_size=20, size=20)
    assert len(chunks) > 1
    assert all(words(c) <= 20 for c in chunks)


TAIL = ["Export cost schedules with their quantity rates."]


@pytest.mark.parametrize(("size", "joins"), [(200, True), (30, False)])
def test_semantic_short_tail_joins_the_previous_chunk_when_it_fits(size, joins):
    head, tail = " ".join(WALLS), " ".join(TAIL)
    assert words(head) <= size
    assert (words(head) + words(tail) <= size) == joins
    chunks = topics(min_size=words(head), size=size, parts=(WALLS, TAIL))
    assert chunks == ([f"{head} {tail}"] if joins else [head, tail])


def test_semantic_minimum_defaults_to_50_tokens():
    assert SemanticChunker(HashEmbedder()).min_size == 50


@pytest.mark.parametrize("size", [1, 49])
def test_semantic_minimum_defaults_to_the_size_when_that_is_smaller(size):
    assert SemanticChunker(HashEmbedder(), size=size).min_size == size


def test_semantic_short_tail_is_never_joined_across_a_cut_inside_a_word():
    def dearer_whole(text):  # the two halves of a long word together cost less than the word
        length = len("".join(text.split()))
        return length + 5 if length > 8 else length

    chunker = SemanticChunker(HashEmbedder(), size=10, counter=dearer_whole)
    chunks = chunker.chunk(make_document("abcdefghij"))
    assert [c.content for c in chunks] == ["abcde", "fghij"]


@pytest.mark.parametrize("min_size", [11, -1])
def test_semantic_minimum_must_lie_within_the_cap(min_size):
    with pytest.raises(ValueError, match="min_size"):
        SemanticChunker(HashEmbedder(), size=10, min_size=min_size)


def test_semantic_does_not_embed_list_numbers_and_cells_on_their_own():
    seen = []

    class Recording(HashEmbedder):
        def embed(self, texts):
            seen.extend(texts)
            return super().embed(texts)

    content = "1.\n\nRender\n\n10 mm\n\nThe wall type holds all of the layers."
    SemanticChunker(Recording(), counter=words).chunk(make_document(content))
    assert seen == [content]


def test_hash_embedder_is_deterministic_with_unit_rows():
    texts = ["A wall, a WALL.", "", "...", "slab layers"]
    vectors = HashEmbedder().embed(texts)
    assert vectors.shape == (4, 256)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, rtol=1e-6)
    np.testing.assert_array_equal(vectors, HashEmbedder().embed(texts))
    assert HashEmbedder(dim=8).embed([]).shape == (0, 8)


def test_count_tokens_skips_special_tokens_and_does_not_warn(monkeypatch, caplog):
    from transformers import BertTokenizer

    vocab = {
        t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "wall", "."])
    }
    tokenizer = BertTokenizer(vocab=vocab, model_max_length=8)
    monkeypatch.setattr(chunking, "_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(logging.getLogger("transformers"), "propagate", True)  # for caplog
    assert count_tokens("Wall wall.") == 3
    assert count_tokens("wall " * 100) == 100
    assert "longer than" not in caplog.text


def test_importing_the_module_loads_no_tokenizer():
    code = "import sys, mp4.chunking; sys.exit('transformers' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


@pytest.fixture
def bert(monkeypatch, tmp_path):
    """The real BERT tokenizer behind `count_tokens`, with a vocabulary small enough to force
    subword splits: "wall" is one piece only at the start of a word."""
    from transformers import BertTokenizer

    letters = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "wall", ".", "-", "/"]
    vocab += [*letters, *("##" + c for c in letters)]
    path = tmp_path / "vocab.txt"
    path.write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizer(vocab=str(path))
    assert tokenizer.tokenize("wall bwall") == ["wall", "b", "##w", "##a", "##l", "##l"]
    monkeypatch.setattr(chunking, "_tokenizer", lambda: tokenizer)


# Everything Python calls a space. The tokenizer deletes some of these instead of splitting there.
SPACES = [chr(i) for i in range(sys.maxunicode + 1) if chr(i).isspace()]


def test_summed_word_counts_never_understate_the_joined_text(bert):
    for space in SPACES:
        text = space.join(["wall", "slab", "wall", "b-wall.", "wall"])
        summed = sum(count_tokens(word) for word in chunking._WORD.findall(text))
        assert count_tokens(text) <= summed, repr(space)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("space", SPACES, ids=lambda c: f"U+{ord(c):04X}")
def test_the_cap_holds_whatever_separates_the_words(bert, kind, space):
    content = space.join(["wall", "slab"] * 30)
    chunks = build(kind, size=10, overlap=4, counter=None).chunk(make_document(content))
    assert all(count_tokens(c.content) <= 10 for c in chunks)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("size,overlap", [(7, 0), (7, 4), (11, 6), (30, 10)])
def test_the_cap_holds_when_a_long_word_is_cut(bert, kind, size, overlap):
    long_words = ["bwallwallx", "wall" * 9, "a/wallwall-wallwall." * 3]
    content = " ".join(f"wall {word} slab." for word in long_words)
    for text in ("bwallwallx", content):
        assert_capped_and_complete(build(kind, size, overlap, counter=None), text, size)


def assert_capped_and_complete(chunker, content, size):
    chunks = chunker.chunk(make_document(content))
    assert all(count_tokens(c.content) <= size for c in chunks)
    covered = set()
    for chunk in chunks:
        start, end = chunk.metadata["start_char"], chunk.metadata["end_char"]
        assert content[start:end] == chunk.content
        covered.update(range(start, end))
    assert all(i in covered for i, c in enumerate(content) if not c.isspace())


@pytest.mark.parametrize("kind", KINDS)
def test_control_characters_alone_give_no_chunks(kind):
    assert build(kind).chunk(make_document("\x0c \x1c\n\n\x0b")) == []


@pytest.mark.parametrize(
    "mark, chunks",
    [
        ("\u2026", ["Press the Open\u2026 entry in the", "menu"]),
        ("...", ["Press the Open...", "entry in the menu"]),
    ],
)
def test_an_ellipsis_character_does_not_end_a_sentence_but_three_full_stops_do(mark, chunks):
    document = make_document(f"Press the Open{mark} entry in the menu")
    assert [c.content for c in build("recursive", size=6, overlap=0).chunk(document)] == chunks
