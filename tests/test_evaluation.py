from graphrag.infrastructure.data import canonical_url, split_queries
from graphrag.pipelines.metrics import calibrate, pareto, retrieval_metrics
from graphrag.search.engine import rrf


def test_unique_article_retrieval_metrics():
    metrics = retrieval_metrics([1, 1, 9, 2], {1, 2, 3}, 3)
    assert metrics["recall@3"] == 2 / 3
    assert metrics["all_evidence@3"] == 0
    assert metrics["mrr@3"] == 1
    assert retrieval_metrics([], set(), 10) == {}
    assert retrieval_metrics([], {1}, 10)["recall@10"] == 0


def test_mrr_is_first_relevant_not_all_evidence():
    result = retrieval_metrics([4, 3, 9], {3, 9}, 3)
    assert result["mrr@3"] == 0.5
    assert result["all_evidence@3"] == 1


def test_rrf_does_not_reward_duplicate_chunks():
    assert rrf([[1, 1, 2]]) == rrf([[1, 2]])


def test_split_is_repeatable_stratified_and_disjoint():
    rows = [
        {"query": f"{kind}-{i}", "question_type": kind}
        for kind in ("null_query", "temporal_query")
        for i in range(20)
    ]
    first = split_queries(rows, 42)
    assert first == split_queries(list(reversed(rows)), 42)
    assert len(first["dev"]) == 8
    assert not {row["query"] for row in first["dev"]} & {row["query"] for row in first["test"]}


def test_null_calibration_uses_passed_dev_only():
    result = calibrate(
        [{"question_type": "null_query"}, {"question_type": "temporal_query"}],
        [{"confidence": 0.1}, {"confidence": 0.9}],
    )
    assert 0.1 < result["threshold"] <= 0.9
    assert result["dev_balanced_accuracy"] == 1


def test_pareto_rejects_dominated_and_keeps_tradeoff():
    points = [
        {"name": "a", "recall@10": 0.8, "estimated_prompt_tokens_mean": 100},
        {"name": "b", "recall@10": 0.7, "estimated_prompt_tokens_mean": 200},
        {"name": "c", "recall@10": 0.9, "estimated_prompt_tokens_mean": 300},
    ]
    assert pareto(points) == ["a", "c"]


def test_tracking_urls_resolve_to_same_article():
    assert (
        canonical_url("https://example.com/article/?utm_source=x") == "https://example.com/article"
    )
