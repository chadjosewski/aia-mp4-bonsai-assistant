"""How well a ranking places the relevant passages.

`ranked` holds passage ids, best first, and `relevant` the ids of all relevant ones. A question
with nothing relevant scores 0 everywhere: a gap in the labels should lower a score, not hide.
"""

from collections.abc import Hashable, Sequence
from collections.abc import Set as AbstractSet
from math import log2


def _hits(ranked: Sequence[Hashable], relevant: AbstractSet, k: int | None = None) -> list[bool]:
    if k is not None and k < 1:
        raise ValueError("k must be at least 1")
    if len(set(ranked)) != len(ranked):
        raise ValueError("a passage is ranked twice, so it would count twice")
    return [r in relevant for r in ranked[:k]]


def recall_at_k(ranked: Sequence[Hashable], relevant: AbstractSet, k: int) -> float:
    """The share of the relevant passages that are in the first k."""
    hits = sum(_hits(ranked, relevant, k))
    return hits / len(relevant) if relevant else 0.0


def precision_at_k(ranked: Sequence[Hashable], relevant: AbstractSet, k: int) -> float:
    """The share of the first k places that hold a relevant passage. An empty place holds none."""
    return sum(_hits(ranked, relevant, k)) / k


def reciprocal_rank(ranked: Sequence[Hashable], relevant: AbstractSet) -> float:
    """1 divided by the place of the first relevant passage. MRR is its mean over questions."""
    return next((1 / n for n, hit in enumerate(_hits(ranked, relevant), 1) if hit), 0.0)


def ndcg_at_k(ranked: Sequence[Hashable], relevant: AbstractSet, k: int) -> float:
    """The first k places weighted by how high they are, against the best order possible."""
    gain = sum(1 / log2(n + 1) for n, hit in enumerate(_hits(ranked, relevant, k), 1) if hit)
    best = sum(1 / log2(n + 1) for n in range(1, min(k, len(relevant)) + 1))
    return gain / best if best else 0.0
