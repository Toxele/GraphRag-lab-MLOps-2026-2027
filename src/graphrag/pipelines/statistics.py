import numpy as np


def paired_difference(rows: list[dict], left: str, right: str, repeats: int = 2000) -> dict:
    values = {
        name: {
            row["query"]: row["recall@10"]
            for row in rows
            if row["strategy"] == name and "recall@10" in row
        }
        for name in (left, right)
    }
    queries = sorted(values[left].keys() & values[right].keys())
    if not queries:
        raise ValueError("No paired answerable queries")
    difference = np.asarray([values[left][query] - values[right][query] for query in queries])
    generator = np.random.default_rng(42)
    samples = []
    for start in range(0, repeats, 100):
        batch = generator.choice(difference, (min(100, repeats - start), len(difference)))
        samples.extend(batch.mean(axis=1))
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "left": left,
        "right": right,
        "difference": float(difference.mean()),
        "ci95": [float(low), float(high)],
        "n": len(queries),
        "repeats": repeats,
        "unit": "paired question bootstrap on one fixed corpus",
    }
