import hashlib
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from graphrag.config import Settings
from graphrag.domain import Strategy
from graphrag.infrastructure.data import canonical_url, digest, read_json, split_queries, write_json
from graphrag.pipelines.metrics import calibrate, pareto, retrieval_metrics
from graphrag.search.engine import Retriever
from graphrag.search.strategies import strategies


def evaluate(settings: Settings, names: list[str] | None = None) -> dict:
    started = time.perf_counter()
    engine = Retriever(settings)
    path = settings.data_dir / "raw/MultiHopRAG.json"
    split = split_queries(read_json(path), settings.seed)
    write_json(
        settings.index_dir / "split.json",
        {
            "seed": settings.seed,
            "queries_sha256": digest(path),
            "dev": [row["query"] for row in split["dev"]],
            "test": [row["query"] for row in split["test"]],
        },
    )
    all_rows = split["dev"] + split["test"]
    missing = [
        row
        for row in all_rows
        if not (
            engine.feature_cache / (hashlib.sha256(row["query"].encode()).hexdigest() + ".json")
        ).exists()
    ]
    if missing:
        missing.sort(key=lambda row: len(row["query"]))
        print(f"Embedding {len(missing)} queries locally", flush=True)
        vectors = engine.vectors.model.query_embed([r["query"] for r in missing], batch_size=32)
        for position, (row, vector) in enumerate(zip(missing, vectors, strict=True)):
            engine.features(row["query"], vector.tolist())
            if position % 100 == 0:
                print(f"Features: {position + 1}/{len(missing)}", flush=True)
    calibration = calibrate(split["dev"], [engine.features(r["query"]) for r in split["dev"]])
    calibration["index_signature"] = engine.signature
    write_json(settings.index_dir / "calibration.json", calibration)
    engine.threshold = calibration["threshold"]
    by_url = {canonical_url(article.url): article.id for article in engine.corpus}
    by_title = {article.title.strip().casefold(): article.id for article in engine.corpus}
    variants = strategies()
    experiments, predictions = [], []
    reused = None
    if names:
        unknown = set(names) - {variant.name for variant in variants}
        if unknown:
            raise ValueError(f"Unknown strategies: {sorted(unknown)}")
        saved = read_json(settings.artifacts_dir / "evaluation.json")
        if (
            saved["queries_sha256"] != digest(path)
            or saved["seed"] != settings.seed
            or saved["index"] != read_json(settings.index_dir / "manifest.json")
        ):
            raise ValueError("Saved evaluation uses different data or index")
        for name, fingerprint in saved["code_sha256"].items():
            if (
                name.startswith(("search/", "infrastructure/"))
                and name != "search/strategies.py"
                and digest(Path(__file__).parents[1] / name) != fingerprint
            ):
                raise ValueError("Retrieval code changed. Run the full evaluation.")
        configured = {variant.name: variant for variant in variants}
        experiments = [row for row in saved["experiments"] if row["name"] not in names]
        if any(
            Strategy.model_validate(row["config"]) != configured[row["name"]] for row in experiments
        ):
            raise ValueError("A retained strategy configuration changed. Run the full evaluation.")
        predictions = [
            row
            for row in read_json(settings.artifacts_dir / "predictions.json")
            if row["strategy"] not in names
        ]
        reused = {
            "names": [row["name"] for row in experiments],
            "previous_code_sha256": saved["code_sha256"],
        }
        variants = [variant for variant in variants if variant.name in names]
    for strategy in variants:
        row = {"name": strategy.name, "config": strategy.model_dump(), "splits": {}}
        for split_name, queries in split.items():
            totals, per_type, token_costs, latency = defaultdict(list), defaultdict(list), [], []
            null_counts = Counter()
            for query in queries:
                expected = set()
                for evidence in query["evidence_list"]:
                    key = by_url.get(canonical_url(evidence["url"]))
                    if key is None:
                        key = by_title.get(evidence["title"].strip().casefold())
                    if key is None:
                        raise ValueError(
                            "Evidence does not resolve to corpus: " + evidence["title"]
                        )
                    expected.add(key)
                result = engine.search(query["query"], strategy)
                retrieved = [hit.article_id for hit in result.hits]
                metrics = {}
                for k in (5, 10):
                    metrics.update(retrieval_metrics(retrieved, expected, k))
                for key, value in metrics.items():
                    totals[key].append(value)
                    per_type[query["question_type"] + "/" + key].append(value)
                is_null = query["question_type"] == "null_query"
                null_counts[
                    "tp"
                    if is_null and result.abstained
                    else "fn"
                    if is_null
                    else "fp"
                    if result.abstained
                    else "tn"
                ] += 1
                cost = (
                    0
                    if result.abstained
                    else engine.context.estimated_prompt_tokens(query["query"], result.context)
                )
                token_costs.append(cost)
                latency.append(result.latency_ms)
                if split_name == "test":
                    predictions.append(
                        {
                            "strategy": strategy.name,
                            "query": query["query"],
                            "question_type": query["question_type"],
                            "relevant": sorted(expected),
                            "retrieved": retrieved,
                            "abstained": result.abstained,
                            "estimated_prompt_tokens": cost,
                            **metrics,
                        }
                    )
            tp, fp, fn, tn = (null_counts[key] for key in ("tp", "fp", "fn", "tn"))
            precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            summary = {key: float(np.mean(value)) for key, value in totals.items()}
            summary.update(
                {
                    "n": len(queries),
                    "question_types": dict(Counter(q["question_type"] for q in queries)),
                    "per_type": {key: float(np.mean(value)) for key, value in per_type.items()},
                    "estimated_prompt_tokens_mean": float(np.mean(token_costs)),
                    "context_encoding": "Prompt length estimated with cl100k_base.",
                    "actual_gateway_input_tokens": 0,
                    "actual_gateway_output_tokens": 0,
                    "latency_cached_retrieval_ms_p50": float(np.median(latency)),
                    "latency_cached_retrieval_ms_p95": float(np.quantile(latency, 0.95)),
                    "null_precision": precision,
                    "null_recall": recall,
                    "null_f1": 2 * precision * recall / max(precision + recall, 1e-9),
                    "null_balanced_accuracy": (recall + tn / max(tn + fp, 1)) / 2,
                    "null_confusion": dict(null_counts),
                }
            )
            row["splits"][split_name] = summary
        experiments.append(row)
        print(strategy.name, row["splits"]["test"]["recall@10"], flush=True)
    chosen = max(
        experiments,
        key=lambda r: (
            r["splits"]["dev"]["recall@10"],
            -r["splits"]["dev"]["estimated_prompt_tokens_mean"],
        ),
    )["name"]
    report = {
        "code_sha256": {
            name: digest(Path(__file__).parents[1] / name)
            for name in (
                "search/context.py",
                "search/engine.py",
                "search/strategies.py",
                "search/query_graph.py",
                "search/fragments.py",
                "infrastructure/graph.py",
                "infrastructure/source_index.py",
                "domain.py",
            )
        },
        "tuning": read_json(settings.artifacts_dir / "tuning.json")
        if (settings.artifacts_dir / "tuning.json").exists()
        else None,
        "reused_evaluation": reused,
        "seed": settings.seed,
        "evaluation_unit": "unique corpus article",
        "null_metric_policy": "excluded from recall/MRR/Hit, separate abstention metrics",
        "queries_sha256": digest(path),
        "index": read_json(settings.index_dir / "manifest.json"),
        "calibration": calibration,
        "chosen_on_dev": chosen,
        "experiments": experiments,
        "pareto_test": pareto(
            [{"name": row["name"], **row["splits"]["test"]} for row in experiments]
        ),
        "seconds": time.perf_counter() - started,
    }
    write_json(settings.artifacts_dir / "evaluation.json", report)
    write_json(settings.artifacts_dir / "predictions.json", predictions)
    engine.vectors.client.close()
    return report
