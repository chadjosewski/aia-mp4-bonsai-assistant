import sys
import types
from typing import ClassVar

import numpy as np
import pytest

from mp4.embedding import EmbeddingCache, HashEmbedder, STEmbedder
from mp4.rerank import CohereReranker, CrossEncoderReranker
from mp4.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, minmax
from mp4.schemas import Chunk, RetrievalResult, stable_id
from mp4.store import FaissStore

TEXTS = [
    "A wall type holds a material layer set.",
    "Openings cut a void in a wall for a door or a window.",
    "Georeferencing places the model on a map with eastings and northings.",
    "A space boundary links a space to the wall around it.",
    "Slabs and roofs are drawn from a profile and extruded.",
    "Grids and levels set out the columns and beams.",
    "Install the add-on from the Blender preferences.",
    "A library holds reusable types such as doors and windows.",
]


def make_chunks(texts=TEXTS) -> list[Chunk]:
    return [Chunk(id=stable_id(i, t), content=t, metadata={}) for i, t in enumerate(texts)]


def retrievers(texts=TEXTS, alpha=0.5):
    chunks, embedder = make_chunks(texts), HashEmbedder()
    dense = DenseRetriever(chunks, embedder.embed(list(texts)), embedder)
    bm25 = BM25Retriever(chunks)
    return {"dense": dense, "bm25": bm25, "hybrid": HybridRetriever(dense, bm25, alpha)}


def ids(results) -> list:
    return [r.chunk.id for r in results]


KINDS = ["dense", "bm25", "hybrid"]
QUERY = "how do I cut a door opening in a wall"


# --- embedders ---


class FakeSentenceTransformer:
    loaded: ClassVar[list[str]] = []

    def __init__(self, model):
        self.loaded.append(model)

    def get_embedding_dimension(self):
        return 3

    def encode(self, texts, normalize_embeddings=False, **kwargs):
        rows = np.array([[len(t), 2.0, 1.0] for t in texts], dtype="float32")
        if normalize_embeddings:  # off by default, as in the library
            rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        return rows


@pytest.fixture
def fake_models(monkeypatch):
    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    FakeSentenceTransformer.loaded = []
    return module


def assert_unit(vectors):
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)


def test_hash_vectors_have_unit_length():
    vectors = HashEmbedder().embed(["a wall", "", "!!!", "wall wall door"])
    assert vectors.shape == (4, 256)
    assert_unit(vectors)


def test_st_vectors_have_unit_length(fake_models):
    embedder = STEmbedder("some-model")
    assert (embedder.name, embedder.dim) == ("some-model", 3)
    assert_unit(embedder.embed(["a", "abcdef"]))
    assert embedder.embed([]).shape == (0, 3)


# --- cache ---


class CountingEmbedder(HashEmbedder):
    def __init__(self, dim=16):
        super().__init__(dim)
        self.seen: list[str] = []

    def embed(self, texts):
        self.seen += texts
        return super().embed(texts)


def test_cache_embeds_each_text_once(tmp_path):
    embedder = CountingEmbedder()
    cache = EmbeddingCache(tmp_path)
    first = cache.embed(embedder, ["a", "b", "a"])
    np.testing.assert_array_equal(first, HashEmbedder(16).embed(["a", "b", "a"]))
    second = EmbeddingCache(tmp_path).embed(embedder, ["b", "c", "a"])
    np.testing.assert_array_equal(second, HashEmbedder(16).embed(["b", "c", "a"]))
    assert embedder.seen == ["a", "b", "c"]


def test_cache_of_no_texts_has_the_right_shape(tmp_path):
    assert EmbeddingCache(tmp_path).embed(HashEmbedder(16), []).shape == (0, 16)


def test_cache_does_not_share_vectors_between_models(tmp_path):
    cache = EmbeddingCache(tmp_path)
    one, two = CountingEmbedder(), CountingEmbedder()
    one.name, two.name = "org/model", "org_model"  # the same file name once slashes are replaced
    cache.embed(one, ["a"])
    cache.embed(two, ["a"])
    assert two.seen == ["a"]


def cut_in_half(data):
    return data[: len(data) // 2]


def cut_the_end(data):
    return data[:-10]


def flip_a_byte(data):
    middle = len(data) // 3
    return data[:middle] + bytes([data[middle] ^ 0xFF]) + data[middle + 1 :]


@pytest.mark.parametrize(
    "damage", [cut_in_half, cut_the_end, flip_a_byte, lambda d: b"", lambda d: b"not a cache"]
)
def test_damaged_cache_is_rebuilt(tmp_path, damage):
    texts = [f"text number {i}" for i in range(20)]
    expected = EmbeddingCache(tmp_path).embed(HashEmbedder(16), texts)
    (path,) = tmp_path.iterdir()
    path.write_bytes(damage(path.read_bytes()))

    embedder = CountingEmbedder()
    np.testing.assert_array_equal(EmbeddingCache(tmp_path).embed(embedder, texts), expected)
    assert embedder.seen == texts
    EmbeddingCache(tmp_path).embed(embedder, texts)
    assert embedder.seen == texts  # the rebuilt file is read back
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


# --- store ---


def test_store_save_and_load_return_the_same_results(tmp_path):
    vectors = HashEmbedder().embed(TEXTS)
    chunk_ids = [c.id for c in make_chunks()]
    store = FaissStore(256)
    store.add(chunk_ids, vectors)
    store.save(tmp_path / "index")
    loaded = FaissStore(256)
    loaded.load(tmp_path / "index")
    for vector in vectors:
        assert loaded.search(vector, 5) == store.search(vector, 5)
    assert store.search(vectors[2], 1)[0][0] == chunk_ids[2]
    assert store.search(vectors[2], 1)[0][1] == pytest.approx(1.0)


def test_store_works_in_a_folder_with_a_non_ascii_name(tmp_path):
    vectors = HashEmbedder().embed(TEXTS)
    store = FaissStore(256)
    store.add([c.id for c in make_chunks()], vectors)
    store.save(tmp_path / "índice-本")
    loaded = FaissStore(256)
    loaded.load(tmp_path / "índice-本")
    assert loaded.search(vectors[0], 8) == store.search(vectors[0], 8)


def test_store_of_the_wrong_size_refuses_to_load(tmp_path):
    FaissStore(8).save(tmp_path)
    with pytest.raises(ValueError, match="dimension"):
        FaissStore(16).load(tmp_path)


def test_store_rejects_bad_vectors_and_repeated_ids():
    store = FaissStore(4)
    one = stable_id(1)
    with pytest.raises(ValueError):
        store.add([one], np.ones((1, 3), dtype="float32"))
    store.add([one], np.ones((1, 4), dtype="float32"))
    with pytest.raises(ValueError, match="already"):
        store.add([one], np.ones((1, 4), dtype="float32"))
    with pytest.raises(ValueError, match="already"):
        store.add([stable_id(2)] * 2, np.ones((2, 4), dtype="float32"))


def test_empty_store_finds_nothing():
    assert FaissStore(4).search(np.ones(4, dtype="float32"), 3) == []


# --- retrievers ---


@pytest.mark.parametrize("kind", KINDS)
def test_results_are_best_first_and_labelled(kind):
    results = retrievers()[kind].retrieve(QUERY, 3)
    assert len(results) == 3
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)
    assert {r.retriever_type for r in results} == {kind}
    assert results[0].chunk.content == TEXTS[1]


@pytest.mark.parametrize("kind", KINDS)
def test_top_k_above_the_corpus_size_returns_all_chunks(kind):
    results = retrievers()[kind].retrieve(QUERY, 100)
    assert sorted(ids(results)) == sorted(c.id for c in make_chunks())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("query", ["zyzzyva qoph", "?!", "the of and"])
def test_query_with_no_known_word_still_returns_results(kind, query):
    assert len(retrievers()[kind].retrieve(query, 3)) == 3


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("query", ["", "   \n\t"])
def test_blank_query_is_refused(kind, query):
    with pytest.raises(ValueError, match="^empty question$"):
        retrievers()[kind].retrieve(query, 3)


@pytest.mark.parametrize("kind", KINDS)
def test_top_k_below_one_is_refused(kind):
    with pytest.raises(ValueError, match="top_k"):
        retrievers()[kind].retrieve(QUERY, 0)


@pytest.mark.parametrize("kind", KINDS)
def test_empty_corpus_returns_nothing(kind):
    assert retrievers(texts=[])[kind].retrieve(QUERY, 3) == []


PLACES = [
    "Hafenstraße is the sample street in the address field.",
    "The Zürich project uses the Swiss grid.",
    "Hafen means harbour, and stra, rich and Z are loose letters.",
]


@pytest.mark.parametrize(
    ("query", "place"),
    [
        ("Hafenstraße", 0),
        ("HAFENSTRASSE", 0),
        ("ZÜRICH", 1),
        ("Zu\u0308rich", 1),  # the umlaut typed as a separate mark
    ],
)
def test_bm25_matches_non_ascii_words_whole(query, place):
    best, second, _ = retrievers(texts=PLACES)["bm25"].retrieve(query, 3)
    assert best.chunk.content == PLACES[place]
    assert best.score > 0
    assert second.score == 0


def test_minmax_lies_between_0_and_1():
    out = minmax(np.array([-3.0, 12.5, 0.0, 7.0]))
    assert (out.min(), out.max()) == (0.0, 1.0)


def test_minmax_of_constant_scores_is_zero():
    np.testing.assert_array_equal(minmax(np.full(4, 2.5)), np.zeros(4))
    assert minmax(np.array([])).size == 0


@pytest.mark.parametrize(("alpha", "like"), [(1.0, "dense"), (0.0, "bm25")])
@pytest.mark.parametrize("query", [QUERY, "doors and windows in a library", "zyzzyva"])
def test_hybrid_at_an_end_orders_as_that_method(alpha, like, query):
    built = retrievers(alpha=alpha)
    assert ids(built["hybrid"].retrieve(query, 8)) == ids(built[like].retrieve(query, 8))


def test_hybrid_mixes_the_normalised_scores():
    built = retrievers(alpha=0.3)
    by_id = {}
    for kind in ("dense", "bm25"):
        results = built[kind].retrieve(QUERY, 8)
        scaled = minmax(np.array([r.score for r in results]))
        by_id[kind] = {r.chunk.id: s for r, s in zip(results, scaled, strict=True)}
    for r in built["hybrid"].retrieve(QUERY, 8):
        expected = 0.3 * by_id["dense"][r.chunk.id] + 0.7 * by_id["bm25"][r.chunk.id]
        assert r.score == pytest.approx(expected)


def test_hybrid_refuses_parts_over_different_chunks():
    built, other = retrievers(), retrievers(texts=TEXTS[:-1])
    with pytest.raises(ValueError, match="same chunks"):
        HybridRetriever(built["dense"], other["bm25"], 0.5)


def test_dense_refuses_vectors_that_do_not_match_the_chunks():
    with pytest.raises(ValueError):
        DenseRetriever(make_chunks(), HashEmbedder().embed(TEXTS[:-1]), HashEmbedder())


# --- rerankers ---


def first_stage() -> list[RetrievalResult]:
    return [RetrievalResult(chunk=c, score=1.0, retriever_type="dense") for c in make_chunks()[:4]]


class FakeCrossEncoder:
    def __init__(self, model):
        pass

    def predict(self, pairs, **kwargs):
        return np.array([len(text) for _, text in pairs], dtype="float32")


class FakeCohereClient:
    def __init__(self, api_key):
        assert api_key == "test-key"

    def rerank(self, model, query, documents, top_n):
        order = sorted(range(len(documents)), key=lambda i: -len(documents[i]))[:top_n]
        results = [types.SimpleNamespace(index=i, relevance_score=len(documents[i])) for i in order]
        return types.SimpleNamespace(results=results)


@pytest.fixture
def cross_encoder(fake_models):
    fake_models.CrossEncoder = FakeCrossEncoder
    return CrossEncoderReranker("some-cross-encoder")


@pytest.fixture
def cohere_module(monkeypatch):
    module = types.ModuleType("cohere")
    module.ClientV2 = FakeCohereClient
    monkeypatch.setitem(sys.modules, "cohere", module)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")


@pytest.fixture(params=["cross_encoder", "cohere"])
def reranker(request):
    if request.param == "cross_encoder":
        return request.getfixturevalue("cross_encoder")
    request.getfixturevalue("cohere_module")
    return CohereReranker("rerank-v3.5")


def test_reranker_orders_by_its_own_score_and_keeps_the_first_rank(reranker):
    results = reranker.rerank(QUERY, first_stage(), 2)
    assert [r.chunk.content for r in results] == [TEXTS[2], TEXTS[1]]
    assert [r.original_rank for r in results] == [3, 2]
    assert [r.score for r in results] == [len(TEXTS[2]), len(TEXTS[1])]


def test_reranker_returns_all_when_top_k_is_larger(reranker):
    assert len(reranker.rerank(QUERY, first_stage(), 10)) == 4


def test_reranker_with_no_candidates_returns_nothing(reranker):
    assert reranker.rerank(QUERY, [], 5) == []


def test_reranker_refuses_a_blank_query(reranker):
    with pytest.raises(ValueError, match="^empty question$"):
        reranker.rerank("  ", first_stage(), 2)


def test_cohere_without_the_package_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "cohere", None)  # makes the import fail
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="uv sync --extra cohere"):
        CohereReranker("rerank-v3.5")


@pytest.mark.parametrize("key", [None, ""])
def test_cohere_without_a_key_names_the_variable(cohere_module, monkeypatch, key):
    if key is None:
        monkeypatch.delenv("COHERE_API_KEY")
    else:
        monkeypatch.setenv("COHERE_API_KEY", key)
    with pytest.raises(RuntimeError, match="COHERE_API_KEY"):
        CohereReranker("rerank-v3.5")


@pytest.mark.parametrize("query, text", [("m2", "An area of 12 m²."), ("CO2", "Less CO₂ here.")])
def test_bm25_finds_a_superscript_or_subscript_typed_as_a_digit(query, text):
    chunks = make_chunks([text, "Walls have types.", "Slabs have layers."])
    best = BM25Retriever(chunks).retrieve(query, 1)[0]
    assert best.chunk.content == text and best.score > 0
