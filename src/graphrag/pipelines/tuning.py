from itertools import product
from statistics import mean

from graphrag.config import Settings
from graphrag.domain import Strategy
from graphrag.infrastructure.data import canonical_url, digest, read_json, split_queries, write_json
from graphrag.search.engine import Retriever


class DevTuner:
    def __init__(self, engine: Retriever, rows: list[dict]) -> None:
        self.engine = engine
        by_url = {canonical_url(article.url): article.id for article in engine.corpus}
        by_title = {article.title.strip().casefold(): article.id for article in engine.corpus}
        self.samples = []
        for row in rows:
            if not row["evidence_list"]:
                continue
            expected = set()
            for evidence in row["evidence_list"]:
                key = by_url.get(canonical_url(evidence["url"]))
                if key is None:
                    key = by_title[evidence["title"].strip().casefold()]
                expected.add(key)
            self.samples.append((row["query"], engine.features(row["query"]), expected))

    def score(self, strategy: Strategy) -> dict:
        recalls, reciprocal = [], []
        for query, features, expected in self.samples:
            ordered, _, _ = self.engine.rank(query, strategy, features)
            selected = ordered[: strategy.k]
            recalls.append(len(set(selected) & expected) / len(expected))
            reciprocal.append(
                next(
                    (1 / position for position, key in enumerate(selected, 1) if key in expected), 0
                )
            )
        return {
            "config": strategy.model_dump(),
            "recall@10": mean(recalls),
            "mrr@10": mean(reciprocal),
        }

    def sweep(self, variants: list[Strategy]) -> list[dict]:
        scores = []
        for position, strategy in enumerate(variants, 1):
            scores.append(self.score(strategy))
            if position % 8 == 0:
                print(f"Dev tuning: {position}/{len(variants)}", flush=True)
        return sorted(scores, key=lambda row: (-row["recall@10"], -row["mrr@10"]))


def tune(settings: Settings) -> dict:
    engine = Retriever(settings)
    source = settings.data_dir / "raw/MultiHopRAG.json"
    try:
        rows = split_queries(read_json(source), settings.seed)["dev"]
        tuner = DevTuner(engine, rows)
        hybrid = tuner.sweep(
            [
                Strategy(name="hybrid-dev", rrf_constant=constant, lexical_weight=weight)
                for constant, weight in product(
                    (10, 30, 60, 100), (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4)
                )
            ]
        )
        base = Strategy.model_validate(hybrid[0]["config"])
        graph = tuner.sweep(
            [
                base.model_copy(
                    update={
                        "name": "graph-dev",
                        "graph_mode": "query",
                        "graph_weight": weight,
                        "protected_hits": protected,
                    }
                )
                for weight, protected in product(
                    (0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.4), (0, 1, 3, 5)
                )
            ]
        )
        sources = tuner.sweep(
            [
                base.model_copy(
                    update={
                        "name": "source-dev",
                        "graph_mode": "query",
                        "graph_weight": graph_weight,
                        "source_weight": source_weight,
                        "protected_hits": 1,
                    }
                )
                for graph_weight, source_weight in product(
                    (0, 0.025, 0.05, 0.1, 0.15, 0.25, 0.4), (0, 0.1, 0.2, 0.4, 0.8, 1.6)
                )
            ]
        )
        metadata = next(row for row in sources if row["config"]["graph_weight"] == 0)
        report = {
            "split": "dev",
            "seed": settings.seed,
            "answerable_queries": len(tuner.samples),
            "queries_sha256": digest(source),
            "index_signature": engine.signature,
            "selection": "Recall@10, then MRR@10. Grid order resolves exact ties.",
            "hybrid": hybrid,
            "graph": graph,
            "selected_hybrid": hybrid[0],
            "selected_query_graph": graph[0],
            "source_variants": sources,
            "selected_metadata": metadata,
            "selected_graph": next(row for row in sources if row["config"]["graph_weight"] > 0),
        }
        write_json(settings.artifacts_dir / "tuning.json", report)
        return report
    finally:
        engine.vectors.client.close()
