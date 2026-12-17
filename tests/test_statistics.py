from graphrag.pipelines.statistics import paired_difference


def test_bootstrap_pairs_queries_and_excludes_null_and_unpaired_rows():
    rows = [
        {"strategy": "a", "query": "one", "recall@10": 0.5},
        {"strategy": "b", "query": "one", "recall@10": 0.75},
        {"strategy": "a", "query": "null"},
        {"strategy": "b", "query": "null"},
        {"strategy": "a", "query": "unpaired", "recall@10": 1.0},
    ]
    result = paired_difference(rows, "a", "b", repeats=100)
    assert result["n"] == 1
    assert result["difference"] == -0.25
    assert result["ci95"] == [-0.25, -0.25]
