import numpy as np


def retrieval_metrics(retrieved: list[int], relevant: set[int], k: int) -> dict[str, float]:
    if not relevant:
        return {}
    selected = list(dict.fromkeys(retrieved))[:k]
    matches = [rank for rank, identifier in enumerate(selected, 1) if identifier in relevant]
    return {
        f"recall@{k}": len(set(selected) & relevant) / len(relevant),
        f"hit@{k}": float(bool(matches)),
        f"mrr@{k}": 1 / matches[0] if matches else 0,
        f"all_evidence@{k}": float(relevant.issubset(selected)),
    }


def pareto(
    points: list[dict], metric: str = "recall@10", cost_metric: str = "estimated_prompt_tokens_mean"
) -> list[str]:
    return [
        p["name"]
        for p in points
        if not any(
            q[metric] >= p[metric]
            and q[cost_metric] <= p[cost_metric]
            and (q[metric] > p[metric] or q[cost_metric] < p[cost_metric])
            for q in points
        )
    ]


def calibrate(rows: list[dict], features: list[dict]) -> dict:
    values = np.asarray([item["confidence"] for item in features])
    labels = np.asarray([row["question_type"] == "null_query" for row in rows])
    best = (-1, 0.0)
    for threshold in np.unique(np.concatenate(([0], np.quantile(values, np.linspace(0, 1, 101))))):
        rejected = values < threshold
        score = (np.mean(rejected[labels]) + np.mean(~rejected[~labels])) / 2
        if score > best[0]:
            best = float(score), float(threshold)
    return {
        "threshold": best[1],
        "dev_balanced_accuracy": best[0],
        "rule": "confidence < threshold",
        "selected_on": "dev only",
    }
