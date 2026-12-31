"""What search setups are run on: the PDFs, the questions, and labels that are fit to use."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path

import numpy as np

from .base import BaseEmbedder, BaseReranker
from .config import Settings
from .experiment import experiment_id
from .llm import UsageMeter
from .load import document_id, load_pdf
from .pipeline import _FORMAT, Pipeline
from .questions import FILES, BroadQuestion, Half, SingleFact, load_questions
from .registry import (
    _MINILM,
    build_chunker,
    build_embedder,
    build_reranker,
    build_stand_in_chunker,
    has_hosted_reranker,
    has_llm_reranker,
    has_stand_in_reranker,
)
from .relevance import (
    MIN_PRECISION,
    MIN_RECALL,
    STAND_IN,
    QuestionLabels,
    _hash,
    _relevant,
    ceiling,
    chunks_fingerprint,
    documents_fingerprint,
    load_judged,
    meets_ceiling,
    question_data,
    question_fingerprint,
)
from .rerank import rules_fingerprint
from .schemas import Chunk


class LabelsUnusable(ValueError):
    """Some labels cannot be used to compare setups; the message says which, and why."""


def index_fingerprint(settings: Settings, documents: str, chunks: str) -> str:
    """Of an index, from the fingerprints of its PDFs and its passages."""
    return _hash([_FORMAT, settings.index_key(), documents, chunks])


def settings_fingerprint(settings: Settings) -> str:
    return _hash(settings.model_dump())


def questions_fingerprint(questions: Sequence[BroadQuestion]) -> str:
    return _hash([question_data(q) for q in questions])


class Inputs:
    """The PDFs, questions and labels, and the parts that several setups share.

    `embed` stands in for the embedders' own on the passages, to use a cache. `stand_in` is for a
    run without models, on labels made without one.

    `paid` allows setups that call a paid service, and `paid_flag` is what a refusal tells the
    reader to add. `meter` and `replies` are for a reranker that is a GPT model, as in
    `build_reranker`.
    """

    def __init__(
        self,
        papers: Path,
        questions: Path,
        labels: Path,
        *,
        single_facts: Sequence[SingleFact] = (),
        embed: Callable[[BaseEmbedder, list[str]], np.ndarray] | None = None,
        stand_in: bool = False,
        paid: bool = False,
        paid_flag: str = "--paid",
        meter: UsageMeter | None = None,
        replies: Path | None = None,
    ):
        self._paths = sorted(p for p in Path(papers).iterdir() if p.suffix.lower() == ".pdf")
        if not self._paths:
            raise ValueError(f"no PDF in {papers}")
        self._questions, self._labels = Path(questions), Path(labels)
        self.single_facts = list(single_facts)
        self._embed = embed or (lambda embedder, texts: embedder.embed(texts))
        self.stand_in, self.paid, self._paid_flag = stand_in, paid, paid_flag
        self._meter, self._replies = meter, replies
        self._chunks: dict[str, list[Chunk]] = {}
        self._embedders: dict[str, BaseEmbedder] = {}
        self._rerankers: dict[str, BaseReranker] = {}
        self._vectors: dict[tuple[str, str], np.ndarray] = {}

    def questions(self, half: Half) -> list[BroadQuestion]:
        return load_questions(self._questions, half)

    @cached_property
    def documents(self) -> str:
        """The fingerprint of the PDFs."""
        return documents_fingerprint(document_id(p.read_bytes()) for p in self._paths)

    @cached_property
    def _loaded(self) -> list:
        # By id, so that a file that is there twice is chunked once, as when it is labelled.
        return list({d.id: d for d in map(load_pdf, self._paths)}.values())

    def refuse_unrunnable(self, setups: Sequence[Settings]) -> None:
        for setup in setups:
            name, reranker = experiment_id(setup), setup.reranker.model
            if has_hosted_reranker(setup) and not self.paid:
                raise ValueError(
                    f"{name} calls a paid service ({reranker}): add {self._paid_flag} to allow it"
                )
            if self.stand_in and reranker and not has_stand_in_reranker(setup):
                raise ValueError(f"{name} names a real reranker in a run without models")
            if self.stand_in and not setup.embedder.model.startswith("hash-bow-"):
                raise ValueError(f"{name} names a real model in a run without models")

    def connect(self, setups: Sequence[Settings]) -> None:
        """Make the clients of paid rerankers, so that a missing key or package shows at once."""
        for setup in filter(has_hosted_reranker, setups):
            self._reranker(setup)

    def paid_note(self, scored: int, questions: int) -> str:
        """What scoring this many setups with a paid reranker may cost, as a line to show."""
        each = questions + len(self.single_facts)
        if not self._replies:
            each += 1  # the first query of all, which is not saved for the question it is of
        left = (
            ""
            if self._meter is None
            else (
                f" The usage meter, which counts OpenAI's calls only, has {self._meter.tokens_left:,} "
                "input tokens left."
            )
        )
        return (
            f"At most {scored * each:,} paid searches; what is saved is not paid for again.{left}"
        )

    def labels(
        self,
        setups: Sequence[Settings],
        half: Half,
        questions: Sequence[BroadQuestion],
        *,
        to_extend: bool = False,
    ) -> dict[str, list[QuestionLabels]]:
        """The judgements for each chunker of the setups, or LabelsUnusable naming every problem.

        The ceiling is that of the tuning half, whichever half is asked for: a miss in the
        held-out half would already be a result of that half. Labels `to_extend` may miss it, since
        an extension that stopped half-way may have to be finished before they meet it again.
        """
        halves: dict[Half, Sequence[BroadQuestion]] = {half: questions}
        halves.setdefault("tune", questions if half == "tune" else self.questions("tune"))
        usable, problems = {}, []
        for kind in dict.fromkeys(s.chunker.kind for s in setups):
            for each, asked in halves.items():
                path = self._labels / kind / FILES[each]
                judged = load_judged(path.parent, each) if path.exists() else None
                if problem := self._problem(judged, each, asked, to_extend):
                    problems.append(f"{kind}, {each} half: {problem} ({path})")
                if each == half:
                    usable[kind] = judged
        if problems:
            raise LabelsUnusable(
                "these labels cannot be used to compare setups:\n  " + "\n  ".join(problems)
            )
        return usable

    def _problem(
        self,
        judged: list[QuestionLabels] | None,
        half: Half,
        questions: Sequence[BroadQuestion],
        to_extend: bool,
    ) -> str | None:
        if judged is None:
            return "there are none"
        asked = {q.id: question_fingerprint(q) for q in questions}
        found = {j.id: j.made_from for j in judged}
        if missing := sorted(asked.keys() - found.keys()):
            return f"incomplete, with none for {', '.join(missing)}"
        if extra := sorted(found.keys() - asked.keys()):
            return f"made for other questions, among them {', '.join(extra)}"
        if other := sorted(i for i in asked if found[i].get("question") != asked[i]):
            return f"made for another wording of {', '.join(other)}"
        if any(m.get("documents") != self.documents for m in found.values()):
            return "made from other PDFs"
        if len({m.get("chunks") for m in found.values()}) != 1:
            return "made from several sets of passages"
        if any((m.get("model") == STAND_IN) != self.stand_in for m in found.values()):
            made = "with a model" if self.stand_in else "without a model"
            return f"made {made}, unlike this run"
        labels = _relevant(judged)
        if half == "tune" and not to_extend and not meets_ceiling(labels):
            precision, recall = ceiling(labels)
            return (
                f"they miss the ceiling, since a perfect search would reach Precision@5 "
                f"{precision:.3f} (at least {MIN_PRECISION:.2f}) and Recall@5 {recall:.3f} (at "
                f"least {MIN_RECALL:.2f})"
            )
        return None

    def made_from(
        self,
        settings: Settings,
        questions: Sequence[BroadQuestion],
        judged: Sequence[QuestionLabels],
    ) -> dict[str, str]:
        """Fingerprints of all that a result depends on, without building anything.

        The passages are those the labels were made from, which `pipeline` holds the index to.
        """
        chunks = judged[0].made_from["chunks"]
        # Named only where it matters, so that earlier results still say all that they need to.
        reranking = {"reranking": rules_fingerprint()} if has_llm_reranker(settings) else {}
        return {
            "settings": settings_fingerprint(settings),
            "questions": questions_fingerprint(questions),
            "labels": _hash([j.model_dump(mode="json") for j in judged]),
            "index": index_fingerprint(settings, self.documents, chunks),
            "single facts": _hash([f.model_dump() for f in self.single_facts]),
            "models": STAND_IN if self.stand_in else "real",
            **reranking,
        }

    def pipeline(self, settings: Settings, judged: Sequence[QuestionLabels]) -> Pipeline:
        """The setup's search, over exactly the passages that were labelled."""
        reranker = self._reranker(settings)
        chunks = self.chunks(settings)
        if chunks_fingerprint(chunks) != judged[0].made_from["chunks"]:
            raise LabelsUnusable(
                f"{settings.chunker.kind}: the labels were made from other passages of these PDFs, "
                "so with other chunker settings or another version of the chunker"
            )
        if settings.retriever.kind == "bm25":
            return Pipeline(settings, chunks, None, None, reranker)
        embedder = self._embedder(settings)
        key = (settings.chunker.model_dump_json(), settings.embedder.model)
        if key not in self._vectors:
            self._vectors[key] = self._embed(embedder, [c.content for c in chunks])
        return Pipeline(settings, chunks, self._vectors[key], embedder, reranker)

    def _embedder(self, settings: Settings) -> BaseEmbedder:
        model = settings.embedder.model
        if model not in self._embedders:
            self._embedders[model] = build_embedder(settings)
        return self._embedders[model]

    def _reranker(self, settings: Settings) -> BaseReranker | None:
        model = settings.reranker.model
        if model is None:
            return None
        if model not in self._rerankers:
            self._rerankers[model] = build_reranker(settings, self._meter, self._replies)
        return self._rerankers[model]

    def chunks(self, settings: Settings) -> list[Chunk]:
        """The passages of the PDFs, as the setup's chunker cuts them."""
        key = settings.chunker.model_dump_json()
        if key not in self._chunks:
            if self.stand_in:
                chunker = build_stand_in_chunker(settings)
            elif settings.chunker.kind == "semantic":
                minilm = self._embedder(settings.changed(embedder={"model": _MINILM}))
                chunker = build_chunker(settings, minilm)
            else:
                chunker = build_chunker(settings, None)
            self._chunks[key] = [c for d in self._loaded for c in chunker.chunk(d)]
        return self._chunks[key]
