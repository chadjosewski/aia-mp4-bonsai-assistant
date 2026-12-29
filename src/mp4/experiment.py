"""Score search setups against the labels, on the same questions and the same PDFs.

The tuning half is what setups are compared on. The held-out half is scored once, for one named
setup, and a file that is kept in the repository says when that was. A saved result names passages
by id and page only, because the book's text is licensed separately.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import datetime
from functools import cached_property
from itertools import product
from pathlib import Path
from typing import NamedTuple
from uuid import UUID

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from .base import BaseEmbedder
from .config import Settings, load_settings
from .files import locked, retried, save_json
from .load import document_id, load_pdf
from .metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from .pipeline import _FORMAT, Pipeline
from .questions import FILES, BroadQuestion, Half, SingleFact, is_quoted, load_questions
from .registry import (
    _MINILM,
    build_chunker,
    build_embedder,
    build_reranker,
    build_stand_in_chunker,
    has_hosted_reranker,
)
from .relevance import (
    DEPTH,
    MIN_PRECISION,
    MIN_RECALL,
    STAND_IN,
    Labels,
    QuestionLabels,
    _hash,
    _plain,
    _relevant,
    ceiling,
    chunks_fingerprint,
    documents_fingerprint,
    judged_ids,
    load_judged,
    meets_ceiling,
    question_fingerprint,
)
from .schemas import Chunk

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
TOLERANCE = 0.05  # how far a metric may move when the same setup is run again

# The reciprocal rank looks at all that is retrieved: as deep as each setup's results were labelled.
METRICS: dict[str, Callable[[list, set], float]] = {
    "ndcg@5": lambda ranked, relevant: ndcg_at_k(ranked, relevant, 5),
    "mrr": reciprocal_rank,
    "recall@5": lambda ranked, relevant: recall_at_k(ranked, relevant, 5),
    "precision@5": lambda ranked, relevant: precision_at_k(ranked, relevant, 5),
}
SINGLE_FACT_METRICS = ("recall@5", "mrr")


class LabelsUnusable(ValueError):
    """Some labels cannot be used to compare setups; the message says which, and why."""


class ResultMismatch(ValueError):
    """The output folder holds results made from other inputs."""


class HeldOutUsed(ValueError):
    """The held-out half was scored before."""


class Retrieved(BaseModel):
    chunk_id: UUID
    page: int
    relevant: bool


class LabelledRetrieved(Retrieved):
    labelled: bool  # False: nobody judged it, and it only counts as not relevant


class QueryResult(BaseModel):
    id: str
    relevant: int  # how many passages are, found or not
    metrics: dict[str, float]
    latency_ms: float
    retrieved: list[Retrieved]  # best first


class BroadResult(QueryResult):
    """A question that was labelled over a pool. A single fact has none."""

    retrieved: list[LabelledRetrieved]
    outside_pool: int  # passages in the first 5 places that were never labelled


class SingleFactResult(BaseModel):
    """Kept apart from the broad questions, whose means it must never enter."""

    metrics: dict[str, float]
    without_passage: int  # facts that no passage states whole; each scores 0
    query_results: list[QueryResult]


class ExperimentResult(BaseModel):
    experiment_id: str
    half: Half
    config: Settings
    metrics: dict[str, float]  # means over the broad questions
    latency_ms: dict[str, float]  # median and p95 for one broad question
    machine: dict[str, str | int]
    query_results: list[BroadResult]
    # The sum over the questions. Each may be relevant after all, so the metrics may be too low.
    outside_pool: int
    single_facts: SingleFactResult | None = None
    made_from: dict[str, str] = {}  # what the result depends on -> its fingerprint


# --- The setups


class _GridFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base: Path  # beside the grid file
    vary: dict[str, list]  # "section.name" -> the values to try


def experiment_id(settings: Settings) -> str:
    """A name for the setup, fit for a file. It leaves out what a setup does not use."""
    parts = [settings.chunker.kind, settings.retriever.kind]
    if settings.retriever.kind == "hybrid":
        parts.append(f"a{settings.retriever.alpha:g}")
    if settings.retriever.kind != "bm25":
        parts.append(settings.embedder.model.split("/")[-1])
    if settings.reranker.model:
        parts.append(f"top{settings.reranker.pool}-{settings.reranker.model.split('/')[-1]}")
    return re.sub(r"[^\w.-]", "_", "-".join(parts))


def _without_unused(setup: Settings, base: Settings) -> Settings:
    """The setup with what its search does not use as in `base`, so that equal setups are equal."""
    if setup.retriever.kind != "hybrid":
        setup = setup.changed(retriever={"alpha": base.retriever.alpha})
    if setup.retriever.kind == "bm25":
        setup = setup.changed(embedder={"model": base.embedder.model})
    return setup


def load_grid(path: Path) -> list[Settings]:
    """Every distinct setup that the file describes."""
    path = Path(path)
    file = _GridFile.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    base = load_settings(path.parent / file.base)
    setups: list[Settings] = []
    for values in product(*file.vary.values()):
        sections: dict[str, dict] = {}
        for key, value in zip(file.vary, values, strict=True):
            section, _, name = key.partition(".")
            sections.setdefault(section, {})[name] = value
        setup = _without_unused(base.changed(**sections), base)
        if setup not in setups:
            setups.append(setup)
    _refuse_shared_ids(setups)
    return setups


def _refuse_shared_ids(setups: Sequence[Settings]) -> None:
    ids = [experiment_id(s).casefold() for s in setups]  # as file names are compared on Windows
    if shared := sorted({i for i in ids if ids.count(i) > 1}):
        raise ValueError(f"several setups would be saved as {', '.join(shared)}")


# --- What the setups are run on


class Inputs:
    """The PDFs, questions and labels, and the parts that several setups share.

    `embed` stands in for the embedders' own on the passages, to use a cache. `stand_in` is for a
    run without models, on labels made without one.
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
    ):
        self._paths = sorted(p for p in Path(papers).iterdir() if p.suffix.lower() == ".pdf")
        if not self._paths:
            raise ValueError(f"no PDF in {papers}")
        self._questions, self._labels = Path(questions), Path(labels)
        self.single_facts = list(single_facts)
        self._embed = embed or (lambda embedder, texts: embedder.embed(texts))
        self.stand_in, self.paid = stand_in, paid
        self._chunks: dict[str, list[Chunk]] = {}
        self._embedders: dict[str, BaseEmbedder] = {}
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
                    f"{name} calls a paid service ({reranker}): add --paid to allow it"
                )
            if self.stand_in and reranker:
                raise ValueError(f"{name} has a reranker, which has no stand-in")
            if self.stand_in and not setup.embedder.model.startswith("hash-bow-"):
                raise ValueError(f"{name} names a real model in a run without models")

    def labels(
        self, setups: Sequence[Settings], half: Half, questions: Sequence[BroadQuestion]
    ) -> dict[str, list[QuestionLabels]]:
        """The judgements for each chunker of the setups, or LabelsUnusable naming every problem.

        The ceiling is that of the tuning half, whichever half is asked for: a miss in the
        held-out half would already be a result of that half.
        """
        halves: dict[Half, Sequence[BroadQuestion]] = {half: questions}
        halves.setdefault("tune", questions if half == "tune" else self.questions("tune"))
        usable, problems = {}, []
        for kind in dict.fromkeys(s.chunker.kind for s in setups):
            for each, asked in halves.items():
                path = self._labels / kind / FILES[each]
                judged = load_judged(path.parent, each) if path.exists() else None
                if problem := self._problem(judged, each, asked):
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
        if half == "tune" and not meets_ceiling(labels):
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
        index = [_FORMAT, settings.index_key(), self.documents, judged[0].made_from["chunks"]]
        return {
            "settings": _hash(settings.model_dump()),
            "questions": _hash([q.model_dump() for q in questions]),
            "labels": _hash([j.model_dump(mode="json") for j in judged]),
            "index": _hash(index),
            "single facts": _hash([f.model_dump() for f in self.single_facts]),
            "models": STAND_IN if self.stand_in else "real",
        }

    def pipeline(self, settings: Settings, judged: Sequence[QuestionLabels]) -> Pipeline:
        """The setup's search, over exactly the passages that were labelled."""
        reranker = build_reranker(settings)
        chunks = self._chunked(settings)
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

    def _chunked(self, settings: Settings) -> list[Chunk]:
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


# --- Running


def _mean(results: Sequence[QueryResult], name: str) -> float:
    return sum(r.metrics[name] for r in results) / len(results)


def _ask(
    ident: str, text: str, relevant: set[UUID], pipeline: Pipeline, metrics: Sequence[str]
) -> QueryResult:
    started = time.perf_counter()
    found = pipeline.retrieve(text, DEPTH)
    seconds = time.perf_counter() - started
    ranked = [r.chunk.id for r in found]
    return QueryResult(
        id=ident,
        relevant=len(relevant),
        metrics={name: METRICS[name](ranked, relevant) for name in metrics},
        latency_ms=1000 * seconds,
        retrieved=[
            Retrieved(
                chunk_id=r.chunk.id,
                page=r.chunk.metadata["page_number"],
                relevant=r.chunk.id in relevant,
            )
            for r in found
        ],
    )


def _ask_broad(
    question: BroadQuestion, relevant: set[UUID], judged: AbstractSet[UUID], pipeline: Pipeline
) -> BroadResult:
    asked = _ask(question.id, question.question, relevant, pipeline, list(METRICS))
    retrieved = [
        LabelledRetrieved(**dict(r), labelled=r.chunk_id in judged) for r in asked.retrieved
    ]
    return BroadResult(
        **{**dict(asked), "retrieved": retrieved},
        outside_pool=sum(not r.labelled for r in retrieved[:5]),
    )


def _ask_single_facts(facts: Sequence[SingleFact], pipeline: Pipeline) -> SingleFactResult:
    """A passage is relevant if it holds the fact's whole quote; no model judges these."""
    plain = [(c.id, _plain(c.content)) for c in pipeline.chunks]
    results = []
    for n, fact in enumerate(facts, 1):
        quote = _plain(fact.quote)
        relevant = {ident for ident, text in plain if is_quoted(quote, text)}
        results.append(_ask(f"fact-{n:03}", fact.question, relevant, pipeline, SINGLE_FACT_METRICS))
    return SingleFactResult(
        metrics={name: _mean(results, name) for name in SINGLE_FACT_METRICS},
        without_passage=sum(not r.relevant for r in results),
        query_results=results,
    )


def _machine(pipeline: Pipeline) -> dict[str, str | int]:
    """What the times were measured on. The computer's own name is left out."""
    dense = getattr(pipeline.retriever, "dense", pipeline.retriever)
    models = [
        getattr(p, "model", None) for p in (getattr(dense, "embedder", None), pipeline.reranker)
    ]
    devices = {str(d) for m in models if (d := getattr(m, "device", None)) is not None}
    if any(d.startswith("cuda") for d in devices):
        import torch  # loaded already, by the model that is on it

        devices = {torch.cuda.get_device_name(d) if d.startswith("cuda") else d for d in devices}
    return {
        "system": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpus": os.cpu_count() or 0,
        "python": platform.python_version(),
        "device": ", ".join(sorted(devices)) or "cpu",
    }


def run(
    settings: Settings,
    questions: Sequence[BroadQuestion],
    labels: Labels,
    half: Half,
    *,
    judged: Mapping[str, AbstractSet[UUID]],
    pipeline: Pipeline,
    single_facts: Sequence[SingleFact] = (),
    made_from: dict[str, str] | None = None,
) -> ExperimentResult:
    """Ask every question of a search that is already built, so that no time to load is counted.

    `judged` holds each question's labelled passages, relevant or not, to tell the ones that a
    model or a quote settled from the ones that no one looked at.
    """
    if not questions:
        raise ValueError("there are no questions")
    if pipeline.settings != settings:
        raise ValueError("the search was built with other settings than the ones to record")
    if wrong := [q.id for q in questions if q.half != half]:
        raise ValueError(f"not of the {half} half: {', '.join(wrong)}")
    if unlabelled := [q.id for q in questions if q.id not in labels or q.id not in judged]:
        raise ValueError(f"no labels for {', '.join(unlabelled)}")
    pipeline.retrieve(questions[0].question, DEPTH)  # the first query of all is slower
    results = [_ask_broad(q, labels[q.id], judged[q.id], pipeline) for q in questions]
    times = [r.latency_ms for r in results]
    return ExperimentResult(
        experiment_id=experiment_id(settings),
        half=half,
        config=settings,
        metrics={name: _mean(results, name) for name in METRICS},
        latency_ms={"median": float(np.median(times)), "p95": float(np.percentile(times, 95))},
        machine=_machine(pipeline),
        query_results=results,
        outside_pool=sum(r.outside_pool for r in results),
        single_facts=_ask_single_facts(single_facts, pipeline) if single_facts else None,
        made_from=made_from or {},
    )


def load_result(path: Path) -> ExperimentResult:
    return ExperimentResult.model_validate_json(Path(path).read_bytes())


def run_grid(
    grid: Sequence[Settings], half: Half = "tune", *, inputs: Inputs, out: Path
) -> list[ExperimentResult]:
    """Run each setup on the tuning half and save it to `out` when it is done.

    The same call again reads what is saved and runs only the rest. Everything that can be refused
    without building an index is refused first.
    """
    if half != "tune":
        raise ValueError("a grid is only run on the tuning half: use `heldout` for one setup")
    if not grid:
        raise ValueError("there are no setups")
    _refuse_shared_ids(grid)
    inputs.refuse_unrunnable(grid)
    questions = inputs.questions(half)
    judged = inputs.labels(grid, half, questions)

    plan = []
    for settings in grid:
        path = Path(out) / f"{experiment_id(settings)}.json"
        made_from = inputs.made_from(settings, questions, judged[settings.chunker.kind])
        saved = load_result(path) if path.exists() else None
        if saved and (changed := [k for k in made_from if saved.made_from.get(k) != made_from[k]]):
            raise ResultMismatch(
                f"{path} was made from other {' and '.join(changed)}: write to another folder, or "
                "run it again as it was"
            )
        plan.append((settings, path, made_from, saved))

    results = []
    for settings, path, made_from, saved in plan:
        if saved:
            log.info("%s: saved already", saved.experiment_id)
            results.append(saved)
            continue
        started = time.perf_counter()
        labels = judged[settings.chunker.kind]
        pipeline = inputs.pipeline(settings, labels)
        built = time.perf_counter()
        result = run(
            settings,
            questions,
            _relevant(labels),
            half,
            judged=judged_ids(labels),
            pipeline=pipeline,
            single_facts=inputs.single_facts,
            made_from=made_from,
        )
        save_json(path, result.model_dump(mode="json"))
        results.append(result)
        log.info(
            "%s: done, %.1f s to build and %.1f s to search",
            result.experiment_id,
            built - started,
            time.perf_counter() - built,
        )
    return results


def rank(results: Sequence[ExperimentResult]) -> list[ExperimentResult]:
    """Best first: NDCG@5, then MRR, then the lower median time, then the id."""
    if held_out := [r.experiment_id for r in results if r.half != "tune"]:
        raise ValueError(
            f"setups are never chosen on the held-out half: {', '.join(held_out)} is a result of it"
        )

    def key(result: ExperimentResult):
        # Rounded, so that two equal means that were summed in another order still tie.
        ndcg, mrr = (round(result.metrics[name], 9) for name in ("ndcg@5", "mrr"))
        return -ndcg, -mrr, result.latency_ms["median"], result.experiment_id

    return sorted(results, key=key)


def best(results: Sequence[ExperimentResult]) -> ExperimentResult:
    if not results:
        raise ValueError("there are no results")
    return rank(results)[0]


# --- The held-out half


def current_commit() -> str:
    """The commit that the code is at, ending in -dirty if tracked files were changed since."""
    command = ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40"]
    try:
        found = subprocess.run(
            [*command, "--exclude=*"], capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError("a held-out run records its commit, and git did not give one") from error
    return found.stdout.strip()


def _listed(guard: Path) -> list[dict]:
    try:
        return json.loads(retried(lambda: guard.read_text(encoding="utf-8")))
    except FileNotFoundError as error:
        raise HeldOutUsed(
            f"{guard} is missing, so earlier runs are unknown: restore it from git"
        ) from error


def _record(guard: Path, earlier: list[dict], entry: dict) -> None:
    """Add the run to the list, unless another was added since `earlier` was read."""
    with locked(guard):
        listed = _listed(guard)
        if listed != earlier:
            raise HeldOutUsed(
                f"another held-out run was recorded in {guard} while this one was getting ready, so "
                "this one asked nothing"
            )
        save_json(guard, [*listed, entry])


def heldout(
    settings: Settings,
    force: bool = False,
    *,
    reason: str | None = None,
    inputs: Inputs,
    guard: Path,
    out: Path,
) -> ExperimentResult:
    """Score one setup on the held-out half, which is done once.

    `guard` lists every such run and is kept in the repository. A run is written there just before
    the questions are asked, so that one that breaks off counts too. A repeat needs `force` and a
    reason, and is listed like the first.
    """
    guard = Path(guard)
    earlier = _listed(guard)
    reason = (reason or "").strip()
    if force and not reason:
        raise ValueError("a repeat of the held-out run needs a reason")
    if earlier and not force:
        last = earlier[-1]
        raise HeldOutUsed(
            f"the held-out half was scored on {last['date']} with {last['setup']}, at commit "
            f"{last['commit']}. It is meant to be scored once"
        )
    if inputs.stand_in:
        raise ValueError("the held-out half is not for a run without models")
    ident = experiment_id(settings)
    path = Path(out) / f"{ident}.held_out-{len(earlier) + 1}.json"
    if path.exists():
        raise HeldOutUsed(f"{path} exists, although {guard} does not list its run")
    inputs.refuse_unrunnable([settings])
    commit = current_commit()

    questions = inputs.questions("held_out")
    judged = inputs.labels([settings], "held_out", questions)[settings.chunker.kind]
    pipeline = inputs.pipeline(settings, judged)
    entry = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "setup": ident,
        "commit": commit,
        "forced_because": reason if force else None,
    }
    _record(guard, earlier, entry)
    result = run(
        settings,
        questions,
        _relevant(judged),
        "held_out",
        judged=judged_ids(judged),
        pipeline=pipeline,
        single_facts=inputs.single_facts,
        made_from=inputs.made_from(settings, questions, judged),
    )
    save_json(path, result.model_dump(mode="json"))
    return result


# --- Running the same setup twice


class Change(NamedTuple):
    metric: str
    first: float
    second: float
    relative: float  # to the first
    passed: bool


class Repeat(NamedTuple):
    passed: bool
    changes: list[Change]


def _figures(path: Path, result: ExperimentResult, with_facts: bool) -> dict[str, float]:
    """Every metric of the result, or an error: one that is missing must not pass unseen."""
    figures, expected = dict(result.metrics), list(METRICS)
    if with_facts:
        if result.single_facts is None:
            raise ValueError(f"{path} has no single facts, and the other result has")
        figures |= {f"single facts {k}": v for k, v in result.single_facts.metrics.items()}
        expected += [f"single facts {name}" for name in SINGLE_FACT_METRICS]
    if missing := [name for name in expected if name not in figures]:
        raise ValueError(f"{path} has no {', '.join(missing)}")
    if unknown := [name for name in figures if name not in expected]:
        raise ValueError(f"{path} has an unknown {', '.join(unknown)}")
    return figures


def compare_repeats(first: Path, second: Path, tolerance: float = TOLERANCE) -> Repeat:
    """Whether every metric of a repeated run is within `tolerance` of the first run's.

    Times are left out: they are not a measure of what was found.
    """
    one, two = load_result(first), load_result(second)
    if (one.experiment_id, one.half, one.made_from) != (
        two.experiment_id,
        two.half,
        two.made_from,
    ):
        raise ValueError(f"{first} and {second} are not two runs of the same setup and inputs")
    with_facts = bool(one.single_facts or two.single_facts)
    before, after = _figures(first, one, with_facts), _figures(second, two, with_facts)
    changes = []
    for name, a in before.items():
        b = after[name]
        relative = abs(b - a) / a if a else (float("inf") if b else 0.0)
        # The margin is for rounding: 0.80 to 0.84 is 5%, and not a hair more.
        changes.append(Change(name, a, b, relative, relative <= tolerance + 1e-9))
    return Repeat(all(c.passed for c in changes), changes)
