from graphrag.domain import Strategy


def strategies() -> list[Strategy]:
    return [
        Strategy(name="dense-raw", mode="dense", context_tokens=4000, compress=False),
        Strategy(name="bm25-compressed", mode="bm25", context_tokens=1800),
        Strategy(name="hybrid-compressed", context_tokens=1800),
        Strategy(name="hybrid-pruned", context_tokens=900),
        Strategy(name="graph-light", graph_weight=0.15, context_tokens=1800),
        Strategy(name="graph-light-pruned", graph_weight=0.15, context_tokens=900),
        Strategy(name="graph-balanced", graph_weight=0.35, context_tokens=1800),
        Strategy(name="graph-pruned", graph_weight=0.35, context_tokens=900),
        Strategy(name="graph-null-gate", graph_weight=0.35, context_tokens=900, abstain=True),
        Strategy(name="hybrid-null-gate", context_tokens=900, abstain=True),
        Strategy(name="hybrid-tuned", rrf_constant=10),
        Strategy(name="hybrid-tuned-pruned", rrf_constant=10, context_tokens=900),
        Strategy(
            name="graph-query",
            rrf_constant=10,
            graph_mode="query",
            graph_weight=0.1,
            protected_hits=1,
        ),
        Strategy(
            name="graph-query-pruned",
            rrf_constant=10,
            graph_mode="query",
            graph_weight=0.1,
            protected_hits=1,
            context_tokens=900,
        ),
        Strategy(
            name="hybrid-metadata",
            rrf_constant=10,
            source_weight=0.8,
            source_mode="metadata",
            protected_hits=1,
        ),
        Strategy(
            name="hybrid-metadata-pruned",
            rrf_constant=10,
            source_weight=0.8,
            source_mode="metadata",
            protected_hits=1,
            context_tokens=900,
        ),
        Strategy(
            name="graph-source",
            rrf_constant=10,
            graph_mode="query",
            graph_weight=0.025,
            source_weight=0.8,
            protected_hits=1,
        ),
        Strategy(
            name="graph-source-pruned",
            rrf_constant=10,
            graph_mode="query",
            graph_weight=0.025,
            source_weight=0.8,
            protected_hits=1,
            context_tokens=900,
        ),
    ]


def get_strategy(name: str) -> Strategy:
    for strategy in strategies():
        if strategy.name == name:
            return strategy
    raise ValueError(f"Unknown strategy: {name}")
