import json

from graphrag.infrastructure.data import write_json
from graphrag.pipelines.metrics import pareto
from graphrag.reporting.costs import measurement_points


def test_measured_cost_uses_identical_questions_and_actual_usage(tmp_path):
    path = tmp_path / "costs.json"
    write_json(
        path,
        {
            "queries": ["one", "two"],
            "records": [
                {
                    "strategy": "a",
                    "query": "one",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                },
                {
                    "strategy": "a",
                    "query": "two",
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
                },
                {"strategy": "b", "query": "one", "usage": {"prompt_tokens": 10}},
                {"strategy": "b", "query": "different", "usage": {"prompt_tokens": 10}},
            ],
        },
    )
    assert measurement_points(path) == [
        {
            "name": "a",
            "sample_size": 2,
            "actual_prompt_tokens_mean": 150,
            "actual_completion_tokens_mean": 15,
            "actual_total_tokens_mean": 165,
        }
    ]
    sample = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**sample, "complete": False})
    assert measurement_points(path) == []


def test_pareto_can_compare_actual_cost():
    points = [
        {"name": "a", "recall@10": 0.8, "actual_cost": 150},
        {"name": "b", "recall@10": 0.7, "actual_cost": 200},
    ]
    assert pareto(points, cost_metric="actual_cost") == ["a"]
