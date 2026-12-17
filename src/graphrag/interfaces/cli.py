import argparse
import asyncio
import json
import sys
from pathlib import Path

from graphrag.config import get_settings


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="MultiHopRAG experiments")
    parser.add_argument(
        "action", choices=("index", "evaluate", "report", "search", "graph", "measure", "tune")
    )
    parser.add_argument("--query")
    parser.add_argument("--only-strategy", action="append")
    parser.add_argument("--strategy", default="graph-source")
    args = parser.parse_args()
    if args.only_strategy and args.action != "evaluate":
        parser.error("--only-strategy requires evaluate")
    settings = get_settings()
    if args.action == "index":
        from graphrag.pipelines.indexing import build

        result = build(settings)
    elif args.action == "evaluate":
        from graphrag.pipelines.evaluation import evaluate

        result = evaluate(settings, args.only_strategy)
    elif args.action == "tune":
        from graphrag.pipelines.tuning import tune

        result = tune(settings)
    elif args.action == "report":
        from graphrag.reporting.render import render

        render(
            settings.artifacts_dir / "evaluation.json",
            Path("reports/generated/report.html"),
        )
        result = {"report": "reports/generated/report.html"}
    elif args.action == "measure":
        from graphrag.pipelines.sampling import measure

        result = asyncio.run(measure(settings))
    elif args.action == "graph":
        from graphrag.infrastructure.graph import KnowledgeGraph

        result = KnowledgeGraph(settings.index_dir / "graph.sqlite").sample()
    else:
        from graphrag.search.engine import Retriever
        from graphrag.search.strategies import get_strategy

        if not args.query:
            parser.error("search requires --query")
        result = Retriever(settings).search(args.query, get_strategy(args.strategy)).model_dump()
    print(json.dumps(result, ensure_ascii=False, indent=2))
