"""First-stage search: dense, BM25 and a weighted mix of the two.

Each retriever scores every chunk, so all three rank the same way and the mix can normalise
both score lists over the whole corpus. Without that, unbounded BM25 scores would swamp
cosine similarities. Equal scores keep the chunks' own order.
"""

import re
import unicodedata
from abc import abstractmethod
from collections import defaultdict

import numpy as np
from rank_bm25 import BM25Okapi

from .base import BaseEmbedder, BaseRetriever
from .schemas import Chunk, RetrievalResult, RetrieverKind
from .store import FaissStore

# Letters and digits of any script; dots, hyphens and underscores join them, as in "v1.4".
_TOKEN = re.compile(r"[^\W_]+(?:[._-][^\W_]+)*")
_BEST_OF_DOCUMENT = 3  # how many of its passages a document is judged by
_STOPWORDS = frozenset(
    """
    a an and are as at be but by can do does for from how i if in into is it its of on or so
    that the their then there these this to was what when where which who why will with you your
""".split()  # noqa: SIM905
)


def _tokenize(text: str) -> list[str]:
    # Composed first, so that a letter typed with a separate accent mark is still one letter.
    folded = unicodedata.normalize("NFKC", text).casefold()
    return [t for t in _TOKEN.findall(folded) if t not in _STOPWORDS]


def check_query(query: str) -> None:
    if not query.strip():
        raise ValueError("empty question")


def minmax(scores: np.ndarray) -> np.ndarray:
    """Scale to 0..1. Scores that are all the same say nothing, so they all become 0."""
    scores = np.asarray(scores, dtype="float64")
    if not scores.size or np.ptp(scores) < 1e-12:
        return np.zeros_like(scores)
    return (scores - scores.min()) / np.ptp(scores)


class _ScoringRetriever(BaseRetriever):
    kind: RetrieverKind

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)

    @abstractmethod
    def scores(self, query: str) -> np.ndarray:
        """One score per chunk, in the chunks' order; higher is better."""

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        check_query(query)
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not self.chunks:
            return []
        scores = self.scores(query)
        return [
            RetrievalResult(chunk=self.chunks[i], score=float(scores[i]), retriever_type=self.kind)
            for i in np.argsort(-scores, kind="stable")[:top_k]
        ]


class DenseRetriever(_ScoringRetriever):
    kind = "dense"

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: BaseEmbedder):
        super().__init__(chunks)
        self.embedder = embedder
        self.store = FaissStore(embedder.dim)
        self.store.add([c.id for c in self.chunks], vectors)
        self._row = {c.id: row for row, c in enumerate(self.chunks)}

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for chunk_id, score in self.store.search(self.embedder.embed([query])[0], len(self.chunks)):
            scores[self._row[chunk_id]] = score
        return scores


class BM25Retriever(_ScoringRetriever):
    kind = "bm25"

    def __init__(self, chunks: list[Chunk]):
        super().__init__(chunks)
        # BM25Okapi cannot be built over nothing, and a chunk needs at least one token.
        corpus = [_tokenize(c.content) or ["_empty_"] for c in self.chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def scores(self, query: str) -> np.ndarray:
        if self.bm25 is None:
            return np.zeros(0)
        return self.bm25.get_scores(_tokenize(query))


class HybridRetriever(_ScoringRetriever):
    """alpha * dense + (1 - alpha) * BM25, each min-max normalised first.

    With a `document_weight`, each passage also gains that much of its document's score, which is
    the mean of the document's best passages, normalised over the documents.
    """

    kind = "hybrid"

    def __init__(
        self, dense: DenseRetriever, bm25: BM25Retriever, alpha: float, document_weight: float = 0.0
    ):
        if [c.id for c in dense.chunks] != [c.id for c in bm25.chunks]:
            raise ValueError("dense and BM25 must hold the same chunks in the same order")
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if not 0 <= document_weight <= 5:
            raise ValueError("document_weight must be between 0 and 5")
        super().__init__(dense.chunks)
        self.dense, self.bm25, self.alpha = dense, bm25, alpha
        self.document_weight = document_weight
        self._documents = _rows_by_document(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        dense, bm25 = minmax(self.dense.scores(query)), minmax(self.bm25.scores(query))
        mixed = self.alpha * dense + (1 - self.alpha) * bm25
        if not self.document_weight:
            return mixed
        best = [np.sort(mixed[rows])[-_BEST_OF_DOCUMENT:].mean() for rows in self._documents]
        gain = np.zeros_like(mixed)
        for rows, score in zip(self._documents, minmax(best), strict=True):
            gain[rows] = score
        return mixed + self.document_weight * gain


def _rows_by_document(chunks: list[Chunk]) -> list[list[int]]:
    """The places of each document's chunks. A chunk that names none is a document of its own."""
    rows = defaultdict(list)
    for row, chunk in enumerate(chunks):
        rows[chunk.metadata.get("document_id") or chunk.id].append(row)
    return list(rows.values())
