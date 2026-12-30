"""Which chunks are relevant to each question: the pool to judge, and the labels.

A chunk is relevant if it fully states a core point of the answer. One that holds a core point's
whole quote does so by construction; a model judges the rest of the pool, or reviewers do. The labels are made
once for each chunker, before any setups are compared, and chunks outside the pool count as not
relevant.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import UUID

from pydantic import BaseModel, TypeAdapter

from .base import BaseLLM
from .files import save_json
from .llm import BadReply, LLMError, _estimate_tokens
from .metrics import precision_at_k, recall_at_k
from .pipeline import Pipeline
from .questions import (
    CHARS_PER_TOKEN,
    FILES,
    BroadQuestion,
    Estimate,
    Half,
    is_quoted,
    quote_positions,
)
from .render import ZERO_WIDTH
from .schemas import Chunk

log = logging.getLogger(__name__)

PROMPT = Path(__file__).resolve().parents[2] / "prompts" / "relevance_v1.md"
REVIEW_RULES = PROMPT.with_name("relevance_review_v1.md")
DEPTH = 10
SEED = 41
ASK_AGAIN = "Your previous reply was rejected: {problem}. Give every verdict again."
ATTEMPTS = 3  # at one question, before it is left without labels
MIN_PRECISION, MIN_RECALL = 0.75, 0.90  # of a perfect search, for the setups to be comparable
STAND_IN = "stand-in"  # the model named by labels that were made without one
BAD_QUESTIONS = 3  # this many in a row are the model's fault and not the questions'

Labels = dict[str, set[UUID]]  # question id -> its relevant chunks


class Judgement(BaseModel):
    chunk_id: UUID
    text: str  # `text_hash` of the passage, to know the same one again under another id
    relevant: bool
    # "earlier": the model found that it states no key point at all, before some were made core
    source: Literal["quote", "model", "earlier"]


class Extension(BaseModel):
    """Passages that were judged later, because more setups were to be compared."""

    setups: list[str]  # the searches whose results had to be labelled
    reason: str
    made_from: dict[str, str]
    added: list[UUID]


class QuestionLabels(BaseModel):
    id: str
    half: Half
    # What the first labels depend on -> its fingerprint. Each extension has its own.
    made_from: dict[str, str]
    judgements: list[Judgement]  # in the order they were made: those of an extension come last
    extensions: list[Extension] = []

    @property
    def first(self) -> list[Judgement]:
        """The judgements that the labels began with."""
        return self.judgements[: len(self.judgements) - sum(len(e.added) for e in self.extensions)]


class Verdict(BaseModel):
    passage: int
    relevant: bool


class Verdicts(BaseModel):
    """What the model returns. Whether it is complete is checked in `_problem`."""

    verdicts: list[Verdict]


class QuoteNotFound(ValueError):
    """A key point's quote is not in the chunks at all, so the text is not the questions' own."""


class LabelMismatch(ValueError):
    """The output folder holds labels made from other inputs."""


class Unlabelled(LLMError):
    """Some questions got no complete reply. All the others are labelled."""

    def __init__(self, failed: list[str]):
        super().__init__(
            f"no complete reply in {ATTEMPTS} attempts, so no labels, for {'; '.join(failed)}"
        )


# --- The pool


class Pool(NamedTuple):
    chunks: list[Chunk]  # shuffled
    quoted: set[UUID]  # those that hold a full quote
    split: int  # quotes that no chunk holds whole
    corpus: dict[str, str]  # fingerprints of everything searched, not only of the pool
    settled: frozenset[UUID] = frozenset()  # not relevant by an earlier verdict


def _plain(text: str) -> str:
    """Loaded text as quotes are matched against it. Every character that prints stays."""
    return " ".join(text.translate(ZERO_WIDTH).split())


def text_hash(content: str) -> str:
    return hashlib.sha256(_plain(content).encode()).hexdigest()


def documents_fingerprint(ids: Iterable[UUID | str]) -> str:
    return _hash(sorted({str(i) for i in ids}))


def chunks_fingerprint(chunks: Iterable[Chunk]) -> str:
    return _hash(sorted([str(c.id), text_hash(c.content)] for c in chunks))


class _DocumentText:
    """A document put together again from its chunks, to find a quote that no chunk holds whole."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = sorted(chunks, key=lambda c: c.metadata["start_char"])
        parts, self._base = [], self.chunks[0].metadata["start_char"]
        end = self._base
        for chunk in self.chunks:
            start, stop = chunk.metadata["start_char"], chunk.metadata["end_char"]
            if stop > end:
                # The chunkers leave out only space, so a gap is always that.
                parts += [" " * (start - end), chunk.content[max(end - start, 0) :]]
                end = stop
        words, self._starts, self._spans, at = [], [], [], 0
        for match in re.finditer(r"\S+", "".join(parts)):
            if word := match.group().translate(ZERO_WIDTH):
                words.append(word)
                self._starts.append(at)  # in the plain text, for the place in the document
                self._spans.append(match.span())
                at += len(word) + 1
        self._plain = " ".join(words)

    def around(self, quote: str) -> list[Chunk]:
        """Every chunk that holds some of the quote."""
        found = {}
        for at in quote_positions(quote, self._plain):
            first = bisect_right(self._starts, at) - 1
            last = bisect_right(self._starts, at + len(quote) - 1) - 1
            start = self._base + self._spans[first][0]
            end = self._base + self._spans[last][1]
            found |= {
                c.id: c
                for c in self.chunks
                if c.metadata["start_char"] < end and c.metadata["end_char"] > start
            }
        return list(found.values())


def build_pools(
    questions: Sequence[BroadQuestion],
    setups: Sequence[Pipeline],
    chunks: list[Chunk],
    depth: int = DEPTH,
) -> dict[str, Pool]:
    """For each question, what any setup finds in its top `depth` and what holds its quotes.

    The setups must all search `chunks`, the output of one chunker.
    """
    known = {c.id: c for c in chunks}
    plain = [(c, _plain(c.content)) for c in chunks]
    by_document = defaultdict(list)
    for chunk in chunks:
        by_document[chunk.metadata["document_id"]].append(chunk)
    corpus = {"documents": documents_fingerprint(by_document), "chunks": chunks_fingerprint(chunks)}
    documents: list[_DocumentText] = []  # only put together if a quote is split

    pools, missing = {}, []
    for question in questions:
        quoted: dict[UUID, Chunk] = {}
        others: dict[UUID, Chunk] = {}
        split = 0
        for point in question.core:
            quote = _plain(point.quote)
            if holding := {c.id: c for c, text in plain if is_quoted(quote, text)}:
                quoted |= holding
                continue
            documents = documents or [_DocumentText(cs) for cs in by_document.values()]
            if parts := {c.id: c for d in documents for c in d.around(quote)}:
                others |= parts
                split += 1
            else:
                missing.append(f"{question.id}, from section {point.section_id}")
        for setup in setups:
            for result in setup.retrieve(question.question, depth):
                if result.chunk.id not in known:
                    raise ValueError("a setup searches other chunks than the ones to be labelled")
                others[result.chunk.id] = known[result.chunk.id]
        # Sorted first, so that the order says nothing about which setup found a chunk or where.
        pool = sorted((quoted | others).values(), key=lambda c: str(c.id))
        random.Random(f"{SEED}/{question.id}").shuffle(pool)
        pools[question.id] = Pool(pool, set(quoted), split, corpus)
    if missing:
        raise QuoteNotFound(
            "these quotes are nowhere in the chunks, so the PDFs are not built from the text that "
            "the questions were made from:\n  " + "\n  ".join(missing)
        )
    return pools


def build_pool(
    question: BroadQuestion, setups: Sequence[Pipeline], chunks: list[Chunk], depth: int = DEPTH
) -> Pool:
    """The pool of one question. For many, `build_pools` reads the chunks only once."""
    return build_pools([question], setups, chunks, depth)[question.id]


# --- Asking the model


def build_prompt(question: BroadQuestion, passages: list[Chunk]) -> str:
    """The question, its core points and the passages, between tags that none of them can contain.

    The passages carry numbers and not their ids: a model copies a short number more reliably.
    """
    parts = [
        ("question", [question.question]),
        ("key-point", [p.text for p in question.core]),
        ("passage", [c.content for c in passages]),
    ]
    code = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:12]
    blocks = [
        f'<{name}-{code} number="{n}">\n{text}\n</{name}-{code}>\n'
        for name, texts in parts
        for n, text in enumerate(texts, 1)
    ]
    return "\n".join([*blocks, f"Give one verdict for each passage, 1 to {len(passages)}."])


def _to_ask(pool: Pool) -> list[Chunk]:
    return [c for c in pool.chunks if c.id not in pool.quoted | pool.settled]


def estimate(questions: Sequence[BroadQuestion], pools: dict[str, Pool]) -> Estimate:
    """What labelling from the start would send if every reply were complete. Makes no call."""
    system = PROMPT.read_text(encoding="utf-8")
    sizes = [
        _estimate_tokens(
            {
                "messages": [system, build_prompt(question, passages)],
                "response_format": Verdicts.model_json_schema(),
            }
        )
        for question in questions
        if (passages := _to_ask(pools[question.id]))
    ]
    return Estimate(len(sizes), sum(sizes) // CHARS_PER_TOKEN)


def _problem(verdicts: list[Verdict], count: int) -> str | None:
    """What keeps a reply from being one verdict for each passage, or None."""
    given = Counter(v.passage for v in verdicts)
    asked = range(1, count + 1)
    for what, numbers in (
        ("it has no verdict for passage", [n for n in asked if n not in given]),
        (
            "it has a verdict for a passage that was not given,",
            [n for n in given if n not in asked],
        ),
        ("it has more than one verdict for passage", [n for n in given if given[n] > 1]),
    ):
        if numbers:
            return f"{what} {', '.join(map(str, sorted(numbers)))}"
    return None


# --- Verdicts of reviewers


class ToReview(BaseModel):
    key: str  # of the question and the passage's text: one that two chunkers cut is read once
    question: str
    core_points: list[str]
    passage: str


class Reviews(BaseModel):
    reviewers: str  # who judged, and how
    verdicts: dict[str, bool]  # by the key of what was reviewed


def review_key(question: BroadQuestion, passage: Chunk) -> str:
    return _hash([question_fingerprint(question), text_hash(passage.content)])[:24]


def to_review(
    questions: Sequence[BroadQuestion], pools: Iterable[Mapping[str, Pool]]
) -> list[ToReview]:
    """What a model would be asked about, for reviewers to judge instead, in an order that says
    nothing about where it was found. `pools` are those of each chunker."""
    asked = {q.id: q for q in questions}
    found = {
        (key := review_key(asked[ident], c)): ToReview(
            key=key,
            question=asked[ident].question,
            core_points=[p.text for p in asked[ident].core],
            passage=c.content,
        )
        for each in pools
        for ident, pool in each.items()
        for c in _to_ask(pool)
    }
    return [found[key] for key in sorted(found)]


class Reviewed(BaseLLM):
    """Stands where the model does, and answers with the verdicts of reviewers."""

    def __init__(self, reviews: Reviews):
        self.verdicts, self.name = reviews.verdicts, reviews.reviewers

    def generate(self, prompt, system_prompt, temperature=None):
        raise NotImplementedError

    def structured(self, prompt, system_prompt, response_model, temperature=None):
        raise NotImplementedError

    def relevant(self, question: BroadQuestion, passages: list[Chunk]) -> set[UUID]:
        keys = {c.id: review_key(question, c) for c in passages}
        if without := sum(key not in self.verdicts for key in keys.values()):
            raise LabelMismatch(f"{question.id}: {without} passages were not reviewed")
        return {ident for ident, key in keys.items() if self.verdicts[key]}


def _rules(reviewed: bool) -> Path:
    return REVIEW_RULES if reviewed else PROMPT


def _ask(question: BroadQuestion, passages: list[Chunk], llm: BaseLLM, system: str) -> set[UUID]:
    """The relevant ones among the passages; BadReply if no reply covers them all."""
    if isinstance(llm, Reviewed):
        return llm.relevant(question, passages)
    prompt = first = build_prompt(question, passages)
    for _ in range(ATTEMPTS):
        try:
            verdicts = llm.structured(prompt, system, Verdicts).verdicts
            problem = _problem(verdicts, len(passages))
        except BadReply as error:
            problem = str(error)
        if problem is None:
            return {passages[v.passage - 1].id for v in verdicts if v.relevant}
        log.info("%s: asked again, %s", question.id, problem)
        prompt = f"{first}\n\n{ASK_AGAIN.format(problem=problem)}"
    raise BadReply(f"{question.id}: {problem}")


# --- A run and its files


def _hash(data: object) -> str:
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def question_data(question: BroadQuestion) -> dict:
    """The question to take a fingerprint of. The flags of its points are left out if every one is
    core, so that it is the same as before a point could be anything else."""
    data = question.model_dump()
    if len(question.core) == len(question.key_points):
        for point in data["key_points"]:
            del point["core"]
    return data


def question_fingerprint(question: BroadQuestion) -> str:
    return _hash(question_data(question))


def _made_from(
    question: BroadQuestion,
    pool: Pool,
    system: str,
    model: str,
    base_url: str | None,
    reviewed: bool = False,
) -> dict[str, str]:
    shown = [[str(c.id), c.content, c.id in pool.quoted] for c in pool.chunks]
    settled = {"settled": _hash(sorted(map(str, pool.settled)))} if pool.settled else {}
    return {
        "question": question_fingerprint(question),
        "pool": _hash(shown),
        **pool.corpus,
        "prompt": f"{_rules(reviewed).name} {_hash(system)}",
        "message": _hash([build_prompt(question, _to_ask(pool)), ASK_AGAIN]),
        "reply": _hash(Verdicts.model_json_schema()),
        "server": "reviewed" if reviewed else base_url or "OpenAI",
        "model": model,
        **settled,
    }


def settle(
    questions: Sequence[BroadQuestion],
    pools: Mapping[str, Pool],
    earlier: Iterable[QuestionLabels],
    *,
    model: str,
    base_url: str | None,
) -> dict[str, Pool]:
    """The pools without what need not be asked again now that only some key points are core.

    A passage that states no key point states no core one either, so its verdict holds, whoever
    judges the rest. It has to
    come from the same model, prompt and passages, for the same question with every point.
    """
    known = {q.id: q for q in earlier}
    now = {
        "prompt": f"{PROMPT.name} {_hash(PROMPT.read_text(encoding='utf-8'))}",
        "reply": _hash(Verdicts.model_json_schema()),
        "server": base_url or "OpenAI",
        "model": model,
    }
    settled = {}
    for question in questions:
        if question.id not in known:
            raise LabelMismatch(f"the earlier labels have none for {question.id}")
        points = [p.model_copy(update={"core": True}) for p in question.key_points]
        whole = question.model_copy(update={"key_points": points})
        pool, labels = pools[question.id], known[question.id]
        inputs = {"question": question_fingerprint(whole), **pool.corpus, **now}
        if changed := [k for k in inputs if labels.made_from.get(k) != inputs[k]]:
            raise LabelMismatch(
                f"the earlier labels of {question.id} were made from another "
                f"{' and '.join(changed)}, so their verdicts do not hold here"
            )
        ruled_out = {j.chunk_id for j in labels.first if not j.relevant}
        here = {c.id for c in pool.chunks}
        settled[question.id] = pool._replace(settled=frozenset(ruled_out & here - pool.quoted))
    return settled


def label(
    questions: Sequence[BroadQuestion],
    pools: dict[str, Pool],
    llm: BaseLLM,
    *,
    out: Path,
    model: str,
    base_url: str | None,
    half: Half = "tune",
) -> Labels:
    """Judge every pool, saving each question's labels to `out` as they are made.

    `out` is for one chunker; `model` and `base_url` say what `llm` calls. The same call again
    continues a run that stopped. A question whose replies stay incomplete gets no labels; the
    others are done first, and then it is an error (`Unlabelled`).
    """
    if wrong := [q.id for q in questions if q.half != half]:
        raise ValueError(f"not of the {half} half: {', '.join(wrong)}")
    if without := [q.id for q in questions if q.id not in pools]:
        raise ValueError(f"no pool for {', '.join(without)}")
    reviewed = isinstance(llm, Reviewed)
    system = _rules(reviewed).read_text(encoding="utf-8")
    inputs = {
        q.id: _made_from(q, pools[q.id], system, model, base_url, reviewed) for q in questions
    }
    path = Path(out) / FILES[half]
    done = {r.id: r for r in load_judged(out, half)} if path.exists() else {}
    _refuse_changed(path, done, inputs)

    def save(question: BroadQuestion, judgements: list[Judgement]) -> None:
        done[question.id] = QuestionLabels(
            id=question.id, half=half, made_from=inputs[question.id], judgements=judgements
        )
        _save(path, done)

    missing = {q.id: pools[q.id] for q in questions if q.id not in done}
    _judge(questions, missing, llm, system, save)
    return _relevant(done.values())


def _save(path: Path, done: Mapping[str, QuestionLabels]) -> None:
    save_json(path, [done[i].model_dump(mode="json") for i in sorted(done)])


def _judge(
    questions: Sequence[BroadQuestion],
    pools: Mapping[str, Pool],
    llm: BaseLLM,
    system: str,
    save: Callable[[BroadQuestion, list[Judgement]], None],
) -> None:
    """Judge the pools, giving each question's judgements to `save` as they are made.

    A question without a pool has nothing left to ask.
    """
    failed: list[str] = []
    in_a_row = 0
    for question in questions:
        if question.id not in pools:
            in_a_row = 0  # a resume asks only for what is missing, which may lie far apart
            continue
        pool = pools[question.id]
        passages = _to_ask(pool)
        try:
            relevant = _ask(question, passages, llm, system) if passages else set()
        except BadReply as error:
            failed.append(str(error))
            in_a_row += 1
            if in_a_row == BAD_QUESTIONS:
                raise LLMError(
                    f"{BAD_QUESTIONS} questions in a row got no complete reply in {ATTEMPTS} "
                    f"attempts each. Without labels: {'; '.join(failed)}"
                ) from error
            continue
        in_a_row = 0
        save(
            question,
            [
                Judgement(
                    chunk_id=c.id,
                    text=text_hash(c.content),
                    relevant=c.id in pool.quoted or c.id in relevant,
                    source="quote"
                    if c.id in pool.quoted
                    else "earlier"
                    if c.id in pool.settled
                    else "model",
                )
                for c in pool.chunks
            ],
        )
        log.info("%s: labelled", question.id)
    if failed:
        raise Unlabelled(failed)


def _refuse_changed(
    path: Path, done: dict[str, QuestionLabels], inputs: dict[str, dict[str, str]]
) -> None:
    for ident, labels in done.items():
        if ident not in inputs:
            raise LabelMismatch(f"{path} has labels for {ident}, which is not among the questions")
        now = inputs[ident]
        if changed := [k for k in now if labels.made_from.get(k) != now[k]]:
            raise LabelMismatch(
                f"{path} has labels for {ident} made from another {' and '.join(changed)}: "
                "write to another folder, or run it again as it was"
            )


def load_judged(dir: Path, half: Half = "tune") -> list[QuestionLabels]:
    """Every judgement of the tuning half, or of the held-out one when asked for by name."""
    if half not in FILES:
        raise ValueError(f"no half is named {half!r}: use {' or '.join(FILES)}")
    path = Path(dir) / FILES[half]
    judged = TypeAdapter(list[QuestionLabels]).validate_json(path.read_bytes())
    if any(q.half != half for q in judged):
        raise ValueError(f"{path} holds labels that are not of the {half} half")
    return judged


def load_labels(dir: Path, half: Half = "tune") -> Labels:
    """The relevant chunks of each question, of the held-out half only when asked for by name."""
    return _relevant(load_judged(dir, half))


def judged_ids(judged: Iterable[QuestionLabels]) -> dict[str, set[UUID]]:
    """The whole pool of each question: every passage with a verdict, relevant or not."""
    return {q.id: {j.chunk_id for j in q.judgements} for q in judged}


def _relevant(judged) -> Labels:
    return {q.id: {j.chunk_id for j in q.judgements if j.relevant} for q in judged}


# --- The ceiling


def ceiling(labels: Labels, k: int = 5) -> tuple[float, float]:
    """The mean Precision@k and Recall@k of a search that ranks every relevant chunk first."""
    if not labels:
        raise ValueError("there are no labels")
    perfect = [(list(relevant), relevant) for relevant in labels.values()]
    return (
        sum(precision_at_k(ranked, relevant, k) for ranked, relevant in perfect) / len(perfect),
        sum(recall_at_k(ranked, relevant, k) for ranked, relevant in perfect) / len(perfect),
    )


def meets_ceiling(labels: Labels) -> bool:
    precision, recall = ceiling(labels)
    return precision >= MIN_PRECISION and recall >= MIN_RECALL
