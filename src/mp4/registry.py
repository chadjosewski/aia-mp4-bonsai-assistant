"""Build each component that the settings name."""

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .base import BaseChunker, BaseEmbedder, BaseReranker, BaseRetriever
from .chunking import TOKENIZER, FixedChunker, RecursiveChunker, SemanticChunker
from .config import LLMSettings, Settings
from .embedding import HashEmbedder, STEmbedder
from .llm import OpenAILLM, UsageMeter
from .rerank import (
    CohereReranker,
    CrossEncoderReranker,
    HashReranker,
    LLMReranker,
    SavedReplies,
)
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .schemas import Chunk

# The semantic chunker's model is the one whose tokenizer counts the chunk sizes.
_MINILM = TOKENIZER.removeprefix("sentence-transformers/")
_STAND_IN_RERANKER = "hash-rerank-"


def build_embedder(settings: Settings) -> BaseEmbedder:
    """`hash-bow-<dim>` names the offline stand-in; anything else is a SentenceTransformers model."""
    model = settings.embedder.model
    if offline := re.fullmatch(r"hash-bow-(\d+)", model):
        return HashEmbedder(int(offline[1]))
    return STEmbedder(model)


def build_chunker(settings: Settings, embedder: BaseEmbedder | None) -> BaseChunker:
    """`embedder` is only reused, by the semantic chunker, when it is already MiniLM.

    Chunk boundaries must not move with the embedding model that is being compared.
    """
    chunker = settings.chunker
    if chunker.kind == "fixed":
        return FixedChunker(chunker.size, chunker.overlap)
    if chunker.kind == "recursive":
        return RecursiveChunker(chunker.size, chunker.overlap)
    if embedder is None or embedder.name.removeprefix("sentence-transformers/") != _MINILM:
        embedder = STEmbedder(_MINILM)
    return SemanticChunker(embedder, chunker.size)


def _rough_tokens(text: str) -> int:
    """Near what the MiniLM tokenizer counts, without loading it: long words are several pieces."""
    return len(re.findall(r"\w{1,8}|[^\w\s]", text))


def build_stand_in_chunker(settings: Settings) -> BaseChunker:
    """The named chunker without its tokenizer and model, to try a run offline."""
    chunker = settings.chunker
    if chunker.kind == "semantic":
        return SemanticChunker(HashEmbedder(), chunker.size, counter=_rough_tokens)
    cls = {"fixed": FixedChunker, "recursive": RecursiveChunker}[chunker.kind]
    return cls(chunker.size, chunker.overlap, counter=_rough_tokens)


def with_stand_ins(grid: Sequence[Settings]) -> list[Settings]:
    """The setups with an offline embedder for each model, the ones the stand-in labels are for,
    and an offline reranker for each reranker. A setup that names stand-ins keeps them."""
    models = dict.fromkeys(s.embedder.model for s in grid)
    names = {
        model: model if model.startswith("hash-bow-") else f"hash-bow-{256 * 2**n}"
        for n, model in enumerate(models)
    }
    return [
        s.changed(
            embedder={"model": names[s.embedder.model]},
            reranker={
                "model": s.reranker.model
                if has_stand_in_reranker(s)
                else stand_in_reranker(s.reranker.model)
            },
        )
        for s in grid
    ]


def stand_in_reranker(model: str | None) -> str | None:
    """The name of the offline stand-in for a reranker, which says what it stands in for."""
    return None if model is None else _STAND_IN_RERANKER + model.split("/")[-1]


def has_stand_in_reranker(settings: Settings) -> bool:
    return (settings.reranker.model or "").startswith(_STAND_IN_RERANKER)


def has_hosted_reranker(settings: Settings) -> bool:
    """Whether searching would send text to a paid service."""
    return (settings.reranker.model or "").startswith("rerank-") or has_llm_reranker(settings)


def has_llm_reranker(settings: Settings) -> bool:
    """Whether a model of OpenAI's orders the passages. Its calls are metered, unlike Cohere's."""
    return (settings.reranker.model or "").startswith("gpt-")


def build_reranker(
    settings: Settings, meter: UsageMeter | None = None, replies: Path | None = None
) -> BaseReranker | None:
    """Cohere's models are named `rerank-...`, OpenAI's `gpt-...` and the offline stand-ins
    `hash-rerank-...`; any other name is a cross-encoder.

    A GPT model needs the `meter`. `replies` is the folder of its saved replies, if they are to be
    used.
    """
    model = settings.reranker.model
    if model is None:
        return None
    if has_stand_in_reranker(settings):
        return HashReranker(model)
    if has_llm_reranker(settings):
        # Always OpenAI itself, wherever the answers are written.
        llm = OpenAILLM(LLMSettings(model=model), meter)
        return LLMReranker(llm, model, SavedReplies(replies) if replies else None)
    if has_hosted_reranker(settings):
        return CohereReranker(model)
    return CrossEncoderReranker(model)


def build(
    settings: Settings,
    chunks: list[Chunk],
    vectors: np.ndarray | None,
    embedder: BaseEmbedder | None = None,
) -> BaseRetriever:
    """The first-stage retriever. `vectors` holds one row per chunk; BM25 needs none.

    Pass `embedder` to reuse the one that made `vectors` and not load the model twice.
    """
    kind = settings.retriever.kind
    if kind == "bm25":
        return BM25Retriever(chunks)
    if vectors is None:
        raise ValueError(f"{kind} retrieval needs the chunks' vectors")
    dense = DenseRetriever(chunks, vectors, embedder or build_embedder(settings))
    if kind == "dense":
        return dense
    mix = settings.retriever
    return HybridRetriever(dense, BM25Retriever(chunks), mix.alpha, mix.document_weight)
