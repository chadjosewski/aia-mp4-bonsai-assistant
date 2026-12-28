import subprocess
import sys
import types
from pathlib import Path
from typing import ClassVar, get_args

import numpy as np
import pytest

from mp4.base import BaseChunker, BaseEmbedder, BaseReranker, BaseRetriever
from mp4.chunking import FixedChunker, RecursiveChunker, SemanticChunker
from mp4.config import ChunkerSettings, Settings, load_settings
from mp4.embedding import HashEmbedder, STEmbedder
from mp4.registry import build, build_chunker, build_embedder, build_reranker
from mp4.rerank import CohereReranker, CrossEncoderReranker
from mp4.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from mp4.schemas import Chunk, RetrieverKind, stable_id

BASELINE = Path(__file__).parents[1] / "config" / "baseline.yaml"
MINILM = "all-MiniLM-L6-v2"


def settings(**sections) -> Settings:
    data = load_settings(BASELINE).model_dump()
    for section, values in sections.items():
        data[section] |= values
    return Settings.model_validate(data)


class FakeModel:
    loaded: ClassVar[list[str]] = []

    def __init__(self, model):
        self.loaded.append(model)

    def get_embedding_dimension(self):
        return 4


@pytest.fixture(autouse=True)
def fake_libraries(monkeypatch):
    models = types.ModuleType("sentence_transformers")
    models.SentenceTransformer = models.CrossEncoder = FakeModel
    cohere = types.ModuleType("cohere")
    cohere.ClientV2 = lambda api_key: None
    monkeypatch.setitem(sys.modules, "sentence_transformers", models)
    monkeypatch.setitem(sys.modules, "cohere", cohere)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    FakeModel.loaded = []


CHUNKS = [Chunk(id=stable_id(i), content=f"wall number {i}", metadata={}) for i in range(6)]
VECTORS = HashEmbedder(32).embed([c.content for c in CHUNKS])


@pytest.mark.parametrize(
    ("kind", "cls"),
    [("dense", DenseRetriever), ("bm25", BM25Retriever), ("hybrid", HybridRetriever)],
)
def test_build_returns_the_named_retriever(kind, cls):
    s = settings(embedder={"model": "hash-bow-32"}, retriever={"kind": kind, "alpha": 0.3})
    retriever = build(s, CHUNKS, VECTORS)
    assert type(retriever) is cls and isinstance(retriever, BaseRetriever)
    assert len(retriever.retrieve("wall", 2)) == 2


def test_every_retriever_kind_is_covered():
    assert set(get_args(RetrieverKind)) == {"dense", "bm25", "hybrid"}


def test_hybrid_gets_the_alpha_from_settings():
    s = settings(embedder={"model": "hash-bow-32"}, retriever={"kind": "hybrid", "alpha": 0.3})
    assert build(s, CHUNKS, VECTORS).alpha == 0.3


def test_bm25_needs_no_vectors_and_loads_no_model():
    retriever = build(settings(retriever={"kind": "bm25"}), CHUNKS, None)
    assert len(retriever.retrieve("wall", 3)) == 3
    assert FakeModel.loaded == []


@pytest.mark.parametrize("kind", ["dense", "hybrid"])
def test_vector_search_without_vectors_is_refused(kind):
    with pytest.raises(ValueError, match="vectors"):
        build(settings(retriever={"kind": kind}), CHUNKS, None)


def test_build_uses_an_embedder_that_is_passed_in():
    embedder = HashEmbedder(32)
    retriever = build(settings(), CHUNKS, VECTORS, embedder=embedder)
    assert retriever.embedder is embedder
    assert FakeModel.loaded == []


def test_vectors_from_another_model_are_refused():
    with pytest.raises(ValueError):
        build(settings(), CHUNKS, np.ones((6, 32), dtype="float32"))  # the model has 4


def test_build_embedder():
    hashed = build_embedder(settings(embedder={"model": "hash-bow-32"}))
    assert isinstance(hashed, HashEmbedder) and hashed.dim == 32
    model = build_embedder(settings(embedder={"model": "all-mpnet-base-v2"}))
    assert isinstance(model, STEmbedder) and isinstance(model, BaseEmbedder)
    assert FakeModel.loaded == ["all-mpnet-base-v2"]


@pytest.mark.parametrize(
    ("kind", "cls"),
    [("fixed", FixedChunker), ("recursive", RecursiveChunker), ("semantic", SemanticChunker)],
)
def test_build_chunker(kind, cls):
    s = settings(chunker={"kind": kind, "size": 150, "overlap": 30})
    chunker = build_chunker(s, HashEmbedder())
    assert type(chunker) is cls and isinstance(chunker, BaseChunker)
    assert chunker.size == 150
    if kind != "semantic":
        assert chunker.overlap == 30


def test_every_chunker_kind_is_covered():
    kinds = get_args(ChunkerSettings.model_fields["kind"].annotation)
    assert set(kinds) == {"fixed", "recursive", "semantic"}


def test_semantic_chunker_uses_minilm_whatever_the_settings_name():
    s = settings(chunker={"kind": "semantic"}, embedder={"model": "all-mpnet-base-v2"})
    other = STEmbedder("all-mpnet-base-v2")
    assert build_chunker(s, other).embedder.name == MINILM


def test_semantic_chunker_loads_minilm_when_there_is_no_embedder():
    chunker = build_chunker(settings(chunker={"kind": "semantic"}), None)  # as for BM25
    assert chunker.embedder.name == MINILM


@pytest.mark.parametrize("name", [MINILM, f"sentence-transformers/{MINILM}"])
def test_semantic_chunker_reuses_a_loaded_minilm(name):
    embedder = STEmbedder(name)
    chunker = build_chunker(settings(chunker={"kind": "semantic"}), embedder)
    assert chunker.embedder is embedder
    assert FakeModel.loaded == [name]


@pytest.mark.parametrize("kind", ["fixed", "recursive"])
def test_other_chunkers_load_no_model(kind):
    build_chunker(settings(chunker={"kind": kind}), HashEmbedder())
    assert FakeModel.loaded == []


@pytest.mark.parametrize(
    ("model", "cls"),
    [
        ("cross-encoder/ms-marco-MiniLM-L-6-v2", CrossEncoderReranker),
        ("BAAI/bge-reranker-base", CrossEncoderReranker),
        ("rerank-v3.5", CohereReranker),
    ],
)
def test_build_reranker(model, cls):
    reranker = build_reranker(settings(reranker={"model": model}))
    assert type(reranker) is cls and isinstance(reranker, BaseReranker)


def test_no_reranker_by_default():
    assert build_reranker(settings()) is None


def test_importing_the_package_loads_no_model_library():
    code = (
        "import sys, mp4.registry; "
        "print([m for m in ('sentence_transformers', 'transformers', 'torch', 'cohere') "
        "if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, check=False, text=True
    )
    assert result.stdout.strip() == "[]", result.stderr
