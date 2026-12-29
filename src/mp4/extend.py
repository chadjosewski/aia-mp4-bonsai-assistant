"""Add passages to labels that exist, when more setups are to be compared than they were made for.

A reranker over the top 20, or another hybrid weight, puts passages in the first places that nobody
judged, and those count as not relevant. Only they are judged here. Every earlier verdict stays,
and what the labels were made from must be as it was: only the pool may grow.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

from .base import BaseLLM
from .questions import FILES, BroadQuestion, Half
from .relevance import (
    PROMPT,
    Extension,
    Judgement,
    LabelMismatch,
    Labels,
    Pool,
    QuestionLabels,
    _judge,
    _made_from,
    _relevant,
    _save,
    chunks_fingerprint,
    documents_fingerprint,
    load_judged,
)
from .schemas import Chunk


def unjudged(pools: Mapping[str, Pool], judged: Iterable[QuestionLabels]) -> dict[str, Pool]:
    """What is in the pools and has no verdict yet. A question with nothing new is left out."""
    known = {q.id: {j.chunk_id for j in q.judgements} for q in judged}
    new = {}
    for ident, pool in pools.items():
        if chunks := [c for c in pool.chunks if c.id not in known[ident]]:
            new[ident] = pool._replace(chunks=chunks, quoted=pool.quoted & {c.id for c in chunks})
    return new


def _rounds(labels: QuestionLabels) -> Iterator[tuple[dict[str, str], list[Judgement]]]:
    """Each time the question was labelled: what that was made from, and what it judged."""
    at = len(labels.judgements) - sum(len(e.added) for e in labels.extensions)
    yield labels.made_from, labels.judgements[:at]
    for extension in labels.extensions:
        found = labels.judgements[at : at + len(extension.added)]
        if [j.chunk_id for j in found] != extension.added:
            raise LabelMismatch(f"the labels of {labels.id} are not those its extensions list")
        yield extension.made_from, found
        at += len(extension.added)


def refuse_changed(
    judged: Sequence[QuestionLabels],
    questions: Sequence[BroadQuestion],
    chunks: list[Chunk],
    *,
    model: str,
    base_url: str | None,
) -> None:
    """Refuse labels that would now be made in another way than they were.

    Each earlier request is put together again from the passages that were judged and compared with
    its fingerprint, so a change in anything but the size of the pool shows.
    """
    asked, known = {q.id: q for q in questions}, {c.id: c for c in chunks}
    if asked.keys() != {q.id for q in judged}:
        raise LabelMismatch("the labels are not complete, or are for other questions than these")
    corpus = {
        "documents": documents_fingerprint(c.metadata["document_id"] for c in chunks),
        "chunks": chunks_fingerprint(chunks),
    }
    system = PROMPT.read_text(encoding="utf-8")
    for labels in judged:
        for made_from, found in _rounds(labels):
            if changed := [k for k in corpus if made_from.get(k) != corpus[k]]:
                raise LabelMismatch(
                    f"the labels of {labels.id} were made from other {' and '.join(changed)}"
                )
            if any(j.chunk_id not in known for j in found):
                raise LabelMismatch(f"the labels of {labels.id} name a passage that is not there")
            pool = Pool(
                [known[j.chunk_id] for j in found],
                {j.chunk_id for j in found if j.source == "quote"},
                0,
                corpus,
            )
            now = _made_from(asked[labels.id], pool, system, model, base_url)
            if changed := [k for k in now if made_from.get(k) != now[k]]:
                raise LabelMismatch(
                    f"the labels of {labels.id} were made from another {' and '.join(changed)}: "
                    "verdicts made in two ways do not mix, so label everything again in a new "
                    "folder"
                )


def extend(
    questions: Sequence[BroadQuestion],
    pools: Mapping[str, Pool],
    llm: BaseLLM,
    *,
    out: Path,
    chunks: list[Chunk],
    setups: Sequence[str],
    reason: str,
    model: str,
    base_url: str | None,
    half: Half = "tune",
) -> Labels:
    """Judge what is in `pools` and not in the labels of `out`, and add it to them.

    `out` is for one chunker, whose passages are `chunks`. `setups` and `reason` are recorded with
    what is added. Each question is saved when it is done, so the same call again goes on after a
    stop. Failures are as in `label`.
    """
    if not reason.strip():
        raise ValueError("an extension of the labels needs a reason")
    if wrong := [q.id for q in questions if q.half != half]:
        raise ValueError(f"not of the {half} half: {', '.join(wrong)}")
    path = Path(out) / FILES[half]
    done = {q.id: q for q in load_judged(out, half)}
    refuse_changed(list(done.values()), questions, chunks, model=model, base_url=base_url)
    system = PROMPT.read_text(encoding="utf-8")
    new = unjudged(pools, done.values())

    def save(question: BroadQuestion, judgements: list[Judgement]) -> None:
        earlier, pool = done[question.id], new[question.id]
        extension = Extension(
            setups=list(setups),
            reason=reason.strip(),
            made_from=_made_from(question, pool, system, model, base_url),
            added=[j.chunk_id for j in judgements],
        )
        done[question.id] = earlier.model_copy(
            update={
                "judgements": [*earlier.judgements, *judgements],
                "extensions": [*earlier.extensions, extension],
            }
        )
        _save(path, done)

    _judge(questions, new, llm, system, save)
    return _relevant(done.values())
