"""How much a passage gains from the document it stands in."""

import json
from pathlib import Path

import pytest
from test_experiment import BASE, GRID, MINILM, grid_file
from test_improve import scored

from mp4 import charts
from mp4.config import Settings
from mp4.embedding import HashEmbedder
from mp4.experiment import experiment_id, load_grid, load_result
from mp4.improve import Trial, improve, with_change, write_final
from mp4.registry import build
from mp4.relevance import _hash
from mp4.retrieval import HybridRetriever
from mp4.schemas import Chunk, stable_id

HYBRID = BASE.changed(retriever={"kind": "hybrid"})


def weighted(value: float) -> Settings:
    return HYBRID.changed(retriever={"document_weight": value})


class Fixed:
    """One side of the mix, with the scores it is given."""

    def __init__(self, chunks, scores):
        self.chunks, self._scores = chunks, scores

    def scores(self, query):
        return self._scores


def search(documents: str, scores: list[float], weight: float) -> HybridRetriever:
    """A chunk for each letter, which names its document; "-" names none. Only one side counts."""
    chunks = [
        Chunk(id=stable_id(n), content="x", metadata={} if d == "-" else {"document_id": d})
        for n, d in enumerate(documents)
    ]
    side = Fixed(chunks, scores)
    return HybridRetriever(side, side, 1.0, weight)


def test_a_passage_gains_the_scaled_mean_of_its_documents_best_three():
    # Hybrid scores as given, since they run from 0 to 1. The documents' own scores:
    # a: (1 + 0.5 + 0.3) / 3 = 0.6, without its fourth; b: (0.8 + 0.2) / 2 = 0.5; "-": 0.1.
    # Scaled to 0..1: a 1, b 0.4 / 0.5 = 0.8, "-" 0.
    made = search("aabba-a", [1.0, 0.5, 0.8, 0.2, 0.3, 0.1, 0.0], 0.5)
    assert made.scores("q") == pytest.approx([1.5, 1.0, 1.2, 0.6, 0.8, 0.1, 0.5])


def test_a_passage_without_a_document_is_one_of_its_own():
    # As two documents of one passage each they score 1 and 0, and as one they would score alike.
    assert search("--", [1.0, 0.0], 1.0).scores("q") == pytest.approx([2.0, 0.0])


@pytest.mark.parametrize(("documents", "weight"), [("aabb", 0.0), ("aaaa", 5.0)])
def test_no_weight_and_one_document_change_nothing(documents, weight):
    scores = [0.4, 1.0, 0.4, 0.0]
    made = search(documents, scores, weight)
    assert list(made.scores("q")) == scores
    assert [r.chunk.id for r in made.retrieve("q", 4)] == [stable_id(n) for n in (1, 0, 2, 3)]


def test_an_empty_index_has_no_scores():
    assert not len(search("", [], 1.0).scores("q"))


@pytest.mark.parametrize("weight", [-0.1, 5.1, float("nan")])
def test_a_weight_out_of_range_is_refused(weight):
    with pytest.raises(ValueError, match="document_weight"):
        weighted(weight)
    with pytest.raises(ValueError, match="document_weight"):
        search("a", [1.0], weight)


def test_the_search_is_built_with_the_weight_of_the_settings():
    chunks = [Chunk(id=stable_id(1), content="wall", metadata={})]
    setup = weighted(0.4).changed(embedder={"model": "hash-bow-8"})
    assert build(setup, chunks, HashEmbedder(8).embed(["wall"])).document_weight == 0.4


def test_the_id_names_the_weight_after_alpha_only_when_there_is_one():
    assert experiment_id(HYBRID) == f"fixed-hybrid-a0.5-{MINILM}"
    assert experiment_id(weighted(0.0)) == experiment_id(HYBRID)
    assert experiment_id(weighted(0.4)) == f"fixed-hybrid-a0.5-d0.4-{MINILM}"
    dense = weighted(0.4).changed(retriever={"kind": "dense"})
    assert experiment_id(dense) == f"fixed-dense-{MINILM}"


def test_a_grid_varies_the_weight_of_hybrid_search_only(tmp_path):
    kinds = ["bm25", "dense", "hybrid"]
    path = grid_file(tmp_path, retriever__kind=kinds, retriever__document_weight=[0, 0.4])
    assert [experiment_id(s) for s in load_grid(path)] == [
        "fixed-bm25", f"fixed-dense-{MINILM}", f"fixed-hybrid-a0.5-{MINILM}",
        f"fixed-hybrid-a0.5-d0.4-{MINILM}",
    ]  # fmt: skip


def test_a_trial_sets_the_weight_and_says_so():
    trial = Trial(change={"retriever.document_weight": 0.4}, reason="r")
    assert with_change(HYBRID, trial) == weighted(0.4)
    assert with_change(BASE, trial) == BASE  # dense search does not use it
    [decision] = improve(scored(HYBRID), [trial], scored)
    assert decision.change == "retriever.document_weight 0.0 to 0.4"


@pytest.mark.parametrize("weight", [0.0, 0.4])
def test_the_final_setup_is_written_with_its_weight(tmp_path, weight):
    path = tmp_path / "final.yaml"
    write_final(path, weighted(weight), base=GRID.parents[1] / "baseline.yaml", run="r",
                decisions=[])  # fmt: skip
    assert load_grid(path) == [weighted(weight)]


def test_saved_results_from_before_load_and_are_still_of_the_same_settings():
    """Two real results from before there was a weight, each with one question left in."""
    paths = sorted((Path(__file__).parent / "data").glob("*.json"))
    assert len(paths) == 2
    for path in paths:
        assert "document_weight" not in json.loads(path.read_text(encoding="utf-8"))["config"]
        made = load_result(path)
        assert made.config.retriever.document_weight == 0
        assert experiment_id(made.config) == made.experiment_id == path.stem
        # So that a run can be continued, and a repeat compared with it.
        assert _hash(made.config.model_dump()) == made.made_from["settings"]


def test_a_weight_is_part_of_what_a_result_was_made_from():
    assert _hash(weighted(0.4).model_dump()) != _hash(HYBRID.model_dump())
    assert Settings.model_validate_json(weighted(0.4).model_dump_json()) == weighted(0.4)


def test_the_charts_compare_a_setup_with_the_weight_to_one_without():
    now, then = charts._flat(weighted(0.4)), charts._flat(HYBRID)
    assert now.keys() == then.keys()
    assert [k for k in now if now[k] != then[k]] == ["retriever.document_weight"]
