"""Score search setups against the labels, on the same questions and the same PDFs.

The tuning half is what setups are compared on. A saved result names passages by id and page only,
because the book's text is licensed separately.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import time
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from .config import Settings, load_settings
from .files import save_json
from .metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from .pipeline import Pipeline
from .questions import BroadQuestion, Half, SingleFact, is_quoted
from .registry import has_llm_reranker
from .relevance import DEPTH, Labels, _plain, _relevant, judged_ids

if TYPE_CHECKING:  # it names the setups by `experiment_id`, so it imports this module
    from .inputs import Inputs

log = logging.getLogger(__name__)


# The reciprocal rank looks at all that is retrieved: as deep as each setup's results were labelled.
METRICS: dict[str, Callable[[list, set], float]] = {
    "ndcg@5": lambda ranked, relevant: ndcg_at_k(ranked, relevant, 5),
    "mrr": reciprocal_rank,
    "recall@5": lambda ranked, relevant: recall_at_k(ranked, relevant, 5),
    "precision@5": lambda ranked, relevant: precision_at_k(ranked, relevant, 5),
}
SINGLE_FACT_METRICS = ("recall@5", "mrr")


class ResultMismatch(ValueError):
    """The output folder holds results made from other inputs."""


class OutsidePool(ValueError):
    """A result cannot be judged, because it found passages that nobody labelled."""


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


class ModelUse(BaseModel):
    name: str
    revision: str | None  # the commit on the model hub; None if it is not from there
    device: str | None  # None for one that is hosted


class ExperimentResult(BaseModel):
    experiment_id: str
    half: Half
    config: Settings
    metrics: dict[str, float]  # means over the broad questions
    latency_ms: dict[str, float]  # median and p95 for one broad question
    machine: dict[str, str | int]
    models: dict[str, ModelUse] = {}  # "embedder" and "reranker", if they are models
    query_results: list[BroadResult]
    # The sum over the questions. Each may be relevant after all, so the metrics may be too low.
    outside_pool: int
    single_facts: SingleFactResult | None = None
    # How many searches, single facts included, took the order of a GPT model from a saved reply. 0
    # if it was asked each time; None without such a model, or in a file from before this was kept.
    # Beside `made_from`, because it may differ between a run and its repeat.
    saved_replies: int | None = None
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
        if settings.retriever.document_weight:
            parts.append(f"d{settings.retriever.document_weight:g}")
    if settings.retriever.kind != "bm25":
        parts.append(settings.embedder.model.split("/")[-1])
    if settings.reranker.model:
        parts.append(f"top{settings.reranker.pool}-{settings.reranker.model.split('/')[-1]}")
    return re.sub(r"[^\w.-]", "_", "-".join(parts))


def _without_unused(setup: Settings, base: Settings) -> Settings:
    """The setup with what its search does not use as in `base`, so that equal setups are equal."""
    if setup.retriever.kind != "hybrid":
        unused = {name: getattr(base.retriever, name) for name in ("alpha", "document_weight")}
        setup = setup.changed(retriever=unused)
    if setup.retriever.kind == "bm25":
        setup = setup.changed(embedder={"model": base.embedder.model})
    if setup.reranker.model is None:
        setup = setup.changed(reranker={"pool": base.reranker.pool})
    return setup


def grid_base(path: Path) -> Path:
    """The settings file that a grid starts from."""
    file = _GridFile.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    return Path(path).parent / file.base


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


# --- Running


def _mean(results: Sequence[QueryResult], name: str) -> float:
    return sum(r.metrics[name] for r in results) / len(results)


def _seconds_saved(pipeline: Pipeline) -> float:
    return getattr(pipeline.reranker, "seconds_saved", 0.0)


def _ask(
    ident: str, text: str, relevant: set[UUID], pipeline: Pipeline, metrics: Sequence[str]
) -> QueryResult:
    before, started = _seconds_saved(pipeline), time.perf_counter()
    found = pipeline.retrieve(text, DEPTH)
    # A reply that was read from a file counts as long as it took when it was asked for.
    seconds = time.perf_counter() - started + _seconds_saved(pipeline) - before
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


def _device(model: object) -> str | None:
    device = getattr(model, "device", None)
    if device is None or not str(device).startswith("cuda"):
        return None if device is None else str(device)
    import torch  # loaded already, by the model that is on it

    return torch.cuda.get_device_name(device)


def _revision(model: object) -> str | None:
    """The commit that the model was loaded from. The model does not say, but the hub's cache on
    this computer lists the commit that the name stood for when it was last loaded."""
    name = getattr(getattr(model, "transformers_model", None), "name_or_path", None)
    if name is None:
        return None
    from huggingface_hub import try_to_load_from_cache  # slow to import; it asks no server

    try:
        path = try_to_load_from_cache(
            name, "config.json", cache_dir=os.getenv("SENTENCE_TRANSFORMERS_HOME")
        )
    except ValueError:  # a folder, and not a name on the hub
        return None
    return Path(path).parent.name if isinstance(path, str) else None


def _models(pipeline: Pipeline) -> dict[str, ModelUse]:
    """The models behind a search. A stand-in is none."""
    dense = getattr(pipeline.retriever, "dense", pipeline.retriever)
    settings = pipeline.settings
    found = {}
    for role, part, name in (
        ("embedder", getattr(dense, "embedder", None), settings.embedder.model),
        ("reranker", pipeline.reranker, settings.reranker.model),
    ):
        if (model := getattr(part, "model", None)) is not None:
            found[role] = ModelUse(name=name, revision=_revision(model), device=_device(model))
    return found


def _machine(pipeline: Pipeline) -> dict[str, str | int]:
    """What the times were measured on. The computer's own name is left out."""
    devices = {m.device for m in _models(pipeline).values() if m.device}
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
    saved_before = getattr(pipeline.reranker, "replies_saved", 0)
    results = [_ask_broad(q, labels[q.id], judged[q.id], pipeline) for q in questions]
    facts = _ask_single_facts(single_facts, pipeline) if single_facts else None
    saved = getattr(pipeline.reranker, "replies_saved", 0) - saved_before
    times = [r.latency_ms for r in results]
    return ExperimentResult(
        experiment_id=experiment_id(settings),
        half=half,
        config=settings,
        metrics={name: _mean(results, name) for name in METRICS},
        latency_ms={"median": float(np.median(times)), "p95": float(np.percentile(times, 95))},
        machine=_machine(pipeline),
        models=_models(pipeline),
        query_results=results,
        outside_pool=sum(r.outside_pool for r in results),
        single_facts=facts,
        saved_replies=saved if has_llm_reranker(settings) else None,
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
    _refuse_mixed_labels(
        Path(out), {s.chunker.kind: made_from["labels"] for s, _, made_from, _ in plan}
    )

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


def _refuse_mixed_labels(out: Path, labels: Mapping[str, str]) -> None:
    """Refuse a folder with results that were scored with another state of the same labels.

    They would be ranked beside the new ones, and a relevant passage that was labelled since
    counts against them only. `labels` holds the fingerprint of each chunker's.
    """
    others = []
    for path in sorted(out.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "experiment_id" not in data or data["half"] != "tune":
            continue
        now = labels.get(data["config"]["chunker"]["kind"])
        if now is not None and data["made_from"].get("labels") != now:
            others.append(data["experiment_id"])
    if others:
        raise ResultMismatch(
            f"{out} holds results that were scored with other labels ({', '.join(others)}): score "
            "every setup again, in a new folder"
        )


def check_models(one: ExperimentResult, two: ExperimentResult) -> None:
    """Refuse to compare results of two embedding models, or of two revisions of any model.

    Another reranker is a change to compare, and so is a search that needs no model. Another device
    gets a warning only: it changes the times, and the scores hardly.
    """
    for role in ("embedder", "reranker"):
        first, second = (_model_named(r.config, role) for r in (one, two))
        if first is None or second is None:
            continue
        uses = one.models.get(role), two.models.get(role)
        revisions = [None if use is None else use.revision for use in uses]
        if (first != second and role == "embedder") or (
            first == second and revisions[0] != revisions[1]
        ):
            at = [r or "an unknown revision" for r in revisions]
            raise ValueError(
                f"{one.experiment_id} and {two.experiment_id} do not compare, because the {role} "
                f"was {first} at {at[0]} and then {second} at {at[1]}: score both again with one"
            )
        devices = [None if use is None else use.device for use in uses]
        if devices[0] != devices[1]:
            log.warning(
                "%s and %s ran their %s on different devices, %s and %s, so their times do not "
                "compare",
                one.experiment_id,
                two.experiment_id,
                role,
                *devices,
            )


def _model_named(settings: Settings, role: str) -> str | None:
    if role == "reranker":
        return settings.reranker.model
    return None if settings.retriever.kind == "bm25" else settings.embedder.model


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
