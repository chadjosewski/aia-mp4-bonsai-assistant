import pytest

from mp4.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

RANKED = list("axbyz")
RELEVANT = {"a", "b", "c"}


def test_the_worked_example():
    assert precision_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.40)
    assert recall_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.667, abs=5e-4)
    assert reciprocal_rank(RANKED, RELEVANT) == 1.0
    assert ndcg_at_k(RANKED, RELEVANT, 5) == pytest.approx(0.704, abs=5e-4)


def test_only_the_first_k_count():
    assert precision_at_k(RANKED, RELEVANT, 2) == 0.5
    assert recall_at_k(RANKED, RELEVANT, 2) == pytest.approx(1 / 3)
    # The best order of two has both places relevant: 1 / (1 + 1 / log2(3)).
    assert ndcg_at_k(RANKED, RELEVANT, 2) == pytest.approx(0.6131, abs=5e-5)


def test_a_short_ranking_is_not_forgiven_its_empty_places():
    assert precision_at_k(["a", "b"], RELEVANT, 5) == pytest.approx(0.40)


def test_reciprocal_rank_is_that_of_the_first_hit():
    assert reciprocal_rank(list("xyc"), RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank(list("xyz"), RELEVANT) == 0


def test_a_perfect_ranking_scores_one_even_with_fewer_relevant_than_k():
    assert ndcg_at_k(list("cabxy"), RELEVANT, 5) == pytest.approx(1)
    assert ndcg_at_k(list("xycab"), RELEVANT, 5) < 1


def test_nothing_relevant_scores_nothing():
    for metric in (precision_at_k, recall_at_k, ndcg_at_k):
        assert metric(RANKED, set(), 5) == 0
    assert reciprocal_rank(RANKED, set()) == 0


def test_a_repeated_passage_or_a_k_below_one_is_refused():
    for metric in (precision_at_k, recall_at_k, ndcg_at_k):
        with pytest.raises(ValueError, match="twice"):
            metric(["a", "a"], RELEVANT, 5)
        with pytest.raises(ValueError, match="at least 1"):
            metric(RANKED, RELEVANT, 0)
    with pytest.raises(ValueError, match="twice"):
        reciprocal_rank(["x", "x", "a"], RELEVANT)
