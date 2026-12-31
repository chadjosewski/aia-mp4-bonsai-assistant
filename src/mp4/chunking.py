"""Cut a Document into chunks of at most `size` tokens, only ever between words.

A word longer than the cap on its own is the one thing that gets cut inside, and two parts of it
never share a chunk, because rejoined they can tokenize into more pieces than they did apart. Each
distinct word is counted once and chunk sizes are sums of those counts. That never understates the
joined text as long as words are separated only where the MiniLM tokenizer separates them too.
"""

import re
from abc import abstractmethod
from bisect import bisect_right
from collections.abc import Callable
from functools import cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

from .base import BaseChunker, BaseEmbedder
from .schemas import Chunk, Document, stable_id

TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"

# Python counts these control characters as spaces but the tokenizer deletes them, which would
# let two "words" fuse into one that costs more than its parts.
_WORD = re.compile(r"(?:\S|[\x0b\x0c\x1c-\x1f\x85])+")
# The character "…" is left out: the book uses it mostly in menu names, as in "Open…", in the
# middle of a sentence. Three full stops do end one.
_SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*$")

# How strong the break before a word is; the recursive chunker tries them in this order.
_PARAGRAPH, _LINE, _SENTENCE, _SPACE, _INSIDE_WORD = range(5)

# Shorter runs (list numbers, table cells) carry too little meaning to be compared alone.
_MIN_SENTENCE_WORDS = 5


@cache
def _tokenizer():
    from transformers import AutoTokenizer  # slow to import, and tests never need it

    return AutoTokenizer.from_pretrained(TOKENIZER)


def count_tokens(text: str) -> int:
    """Word pieces in `text`, without the special tokens."""
    # verbose=False: counting text longer than the model accepts is not a mistake.
    return len(_tokenizer()(text, add_special_tokens=False, verbose=False)["input_ids"])


class _Word(NamedTuple):
    start: int
    end: int
    tokens: int
    break_before: int
    ends_sentence: bool


Span = tuple[int, int]  # a half-open range of word indexes


def _total(words: list[_Word], span: Span) -> int:
    return sum(w.tokens for w in words[span[0] : span[1]])


class _WordChunker(BaseChunker):
    """What the chunkers share: they differ only in how they group the words."""

    def __init__(self, size: int, counter: Callable[[str], int] | None):
        if size < 1:
            raise ValueError("size must be at least 1")
        self.size = size
        self._count = cache(counter or count_tokens)

    def chunk(self, document: Document) -> list[Chunk]:
        words = self._words(document.content)
        if not words:
            return []
        chunks = []
        for index, (lo, hi) in enumerate(self._spans(document.content, words)):
            start, end = words[lo].start, words[hi - 1].end
            chunks.append(
                Chunk(
                    id=stable_id(document.id, start, end),
                    content=document.content[start:end],
                    metadata={
                        "document_id": str(document.id),
                        "source": document.metadata["source"],
                        "page_number": bisect_right(document.metadata["page_starts"], start),
                        "start_char": start,
                        "end_char": end,
                        "chunk_index": index,
                    },
                )
            )
        return chunks

    @abstractmethod
    def _spans(self, content: str, words: list[_Word]) -> list[Span]: ...

    def _words(self, content: str) -> list[_Word]:
        words: list[_Word] = []
        previous_end = 0
        for match in _WORD.finditer(content):
            if match.group().isspace():
                continue  # only deleted control characters: nothing to put in a chunk
            gap = content[previous_end : match.start()]
            if gap.count("\n") >= 2:
                strength = _PARAGRAPH
            elif "\n" in gap:
                strength = _LINE
            elif words and words[-1].ends_sentence:
                strength = _SENTENCE
            else:
                strength = _SPACE
            for start, end in self._fit(content, *match.span()):
                text = content[start:end]
                ends = end == match.end() and _SENTENCE_END.search(text) is not None
                words.append(_Word(start, end, self._count(text), strength, ends))
                strength = _INSIDE_WORD
            previous_end = match.end()
        return words

    def _fit(self, content: str, start: int, end: int) -> list[tuple[int, int]]:
        """The word as it is, or halved until every part fits under the cap."""
        if end - start == 1 or self._count(content[start:end]) <= self.size:
            return [(start, end)]
        middle = (start + end) // 2
        return self._fit(content, start, middle) + self._fit(content, middle, end)

    def _pack(self, words: list[_Word], span: Span) -> list[Span]:
        """Cut a span into runs of as many words as fit under the cap."""
        spans, first, total = [], span[0], 0
        for i in range(*span):
            cut_word = words[i].break_before == _INSIDE_WORD
            if i > first and (cut_word or total + words[i].tokens > self.size):
                spans.append((first, i))
                first, total = i, 0
            total += words[i].tokens
        spans.append((first, span[1]))
        return spans


class _OverlappingChunker(_WordChunker):
    def __init__(self, size: int, overlap: int, counter: Callable[[str], int] | None):
        super().__init__(size, counter)
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than size")
        self.overlap = overlap

    def _merge(self, words: list[_Word], pieces: list[Span]) -> list[Span]:
        """Join neighbouring pieces up to the cap; the next chunk repeats the last whole pieces."""
        spans: list[Span] = []
        held: list[tuple[Span, int]] = []
        total = 0
        for piece in pieces:
            tokens = _total(words, piece)
            cut_word = words[piece[0]].break_before == _INSIDE_WORD
            if held and (cut_word or total + tokens > self.size):
                spans.append((held[0][0][0], held[-1][0][1]))
                while held and (cut_word or total > self.overlap or total + tokens > self.size):
                    total -= held.pop(0)[1]
            held.append((piece, tokens))
            total += tokens
        spans.append((held[0][0][0], held[-1][0][1]))
        return spans


class FixedChunker(_OverlappingChunker):
    """Windows of as many words as fit, ignoring the text's structure."""

    def __init__(
        self, size: int = 200, overlap: int = 40, counter: Callable[[str], int] | None = None
    ):
        super().__init__(size, overlap, counter)

    def _spans(self, content: str, words: list[_Word]) -> list[Span]:
        return self._merge(words, [(i, i + 1) for i in range(len(words))])


class RecursiveChunker(_OverlappingChunker):
    """Break at paragraphs, then lines, sentences and words, and only as far down as needed."""

    def __init__(
        self, size: int = 200, overlap: int = 40, counter: Callable[[str], int] | None = None
    ):
        super().__init__(size, overlap, counter)

    def _spans(self, content: str, words: list[_Word]) -> list[Span]:
        return self._merge(words, self._split(words, (0, len(words)), _PARAGRAPH))

    def _split(self, words: list[_Word], span: Span, strength: int) -> list[Span]:
        lo, hi = span
        cut_word = any(w.break_before == _INSIDE_WORD for w in words[lo + 1 : hi])
        if hi - lo == 1 or (not cut_word and _total(words, span) <= self.size):
            return [span]
        edges = [lo, *(i for i in range(lo + 1, hi) if words[i].break_before <= strength), hi]
        return [
            piece for part in pairwise(edges) for piece in self._split(words, part, strength + 1)
        ]


class SemanticChunker(_WordChunker):
    """Cut where neighbouring sentences differ most in meaning, or where the cap is reached.

    A difference in meaning ends a chunk only once it holds `min_size` tokens, because a few words
    on their own seldom answer anything. The cap still wins. `min_size` defaults to 50, or to
    `size` when that is smaller.
    """

    def __init__(
        self,
        embedder: BaseEmbedder,
        size: int = 200,
        percentile: float = 80,
        counter: Callable[[str], int] | None = None,
        min_size: int | None = None,
    ):
        super().__init__(size, counter)
        min_size = min(50, size) if min_size is None else min_size
        if not 0 <= min_size <= size:
            raise ValueError(f"min_size ({min_size}) must be between 0 and size ({size})")
        self.embedder = embedder
        self.percentile = percentile
        self.min_size = min_size

    def _spans(self, content: str, words: list[_Word]) -> list[Span]:
        sentences = self._sentences(words)
        vectors = self.embedder.embed(
            [content[words[lo].start : words[hi - 1].end] for lo, hi in sentences]
        )
        distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = np.percentile(distances, self.percentile) if len(distances) else 0.0

        spans = []
        first, total = 0, _total(words, sentences[0])
        for (lo, hi), distance in zip(sentences[1:], distances, strict=True):
            tokens = _total(words, (lo, hi))
            cut_word = words[lo].break_before == _INSIDE_WORD
            breakpoint_reached = distance > threshold and total >= self.min_size
            if cut_word or breakpoint_reached or total + tokens > self.size:
                spans.append((first, lo))
                first, total = lo, 0
            total += tokens
        spans.append((first, len(words)))
        self._join_short_tail(words, spans)
        return spans

    def _join_short_tail(self, words: list[_Word], spans: list[Span]) -> None:
        if len(spans) < 2 or words[spans[-1][0]].break_before == _INSIDE_WORD:
            return
        joined = (spans[-2][0], spans[-1][1])
        if _total(words, spans[-1]) < self.min_size and _total(words, joined) <= self.size:
            spans[-2:] = [joined]

    def _sentences(self, words: list[_Word]) -> list[Span]:
        # A sentence also ends at a blank line, since headings carry no full stop.
        edges = [0]
        for i in range(1, len(words)):
            ends_here = words[i].break_before == _PARAGRAPH or words[i - 1].ends_sentence
            if ends_here and i - edges[-1] >= _MIN_SENTENCE_WORDS:
                edges.append(i)
        if len(edges) > 1 and len(words) - edges[-1] < _MIN_SENTENCE_WORDS:
            edges.pop()
        edges.append(len(words))
        return [piece for span in pairwise(edges) for piece in self._pack(words, span)]
