from pathlib import Path

import pytest
from pydantic import ValidationError

from mp4.config import Settings, load_settings

BASELINE = Path(__file__).parents[1] / "config" / "baseline.yaml"


def changed(section: str, **values) -> Settings:
    data = load_settings(BASELINE).model_dump()
    data[section] |= values
    return Settings.model_validate(data)


def test_baseline_values():
    s = load_settings(BASELINE)
    assert (s.chunker.kind, s.chunker.size, s.chunker.overlap) == ("fixed", 200, 40)
    assert s.embedder.model == "all-MiniLM-L6-v2"
    assert s.retriever.kind == "dense"
    assert s.reranker.model is None
    assert (s.llm.model, s.llm.api_key_env) == ("gpt-5.4-mini", "OPENAI_API_KEY")
    assert s.top_k == 10


@pytest.mark.parametrize(
    ("section", "values"),
    [
        ("chunker", {"kind": "sliding"}),
        ("chunker", {"overlap": 200}),
        ("chunker", {"size": 201}),
        ("chunker", {"sise": 100}),
        ("retriever", {"kind": "sparse"}),
        ("retriever", {"alpha": 1.5}),
        ("llm", {"api_key": "x"}),
    ],
)
def test_bad_values_are_rejected(section, values):
    with pytest.raises(ValidationError):
        changed(section, **values)


def test_unknown_top_level_key_is_rejected():
    data = load_settings(BASELINE).model_dump() | {"topk": 3}
    with pytest.raises(ValidationError):
        Settings.model_validate(data)


def test_index_key_follows_chunker_and_embedder_only():
    base = load_settings(BASELINE)
    assert base.index_key() == load_settings(BASELINE).index_key()
    assert changed("chunker", size=100).index_key() != base.index_key()
    assert changed("embedder", model="all-mpnet-base-v2").index_key() != base.index_key()
    assert base.model_copy(update={"top_k": 9}).index_key() == base.index_key()
    assert changed("retriever", alpha=0.3).index_key() == base.index_key()


def test_reranker_pool_below_top_k_is_rejected():
    with pytest.raises(
        ValidationError, match=r"reranker\.pool \(3\) must be at least top_k \(10\)"
    ):
        changed("reranker", model="cross-encoder/ms-marco-MiniLM-L-6-v2", pool=3)


def test_reranker_pool_is_not_checked_without_a_reranker():
    assert changed("reranker", model=None, pool=3).reranker.pool == 3


def test_reranker_pool_equal_to_top_k_is_accepted():
    assert changed("reranker", pool=5).reranker.pool == 5


def test_a_changed_copy_is_checked_and_leaves_the_first_as_it_was():
    base = load_settings(BASELINE)
    assert base.changed(retriever={"kind": "bm25"}).retriever.kind == "bm25"
    assert base.retriever.kind == "dense"
    for wrong in ({"retriever": {"kind": "sparse"}}, {"search": {"k": 1}}, {"top_k": {"k": 1}}):
        with pytest.raises(ValueError):
            base.changed(**wrong)
