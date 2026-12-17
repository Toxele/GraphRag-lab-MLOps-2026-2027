import hashlib
from asyncio import sleep

from graphrag.config import Settings
from graphrag.infrastructure.data import read_json, write_json
from graphrag.infrastructure.gateway import Gateway, GatewayRateLimited
from graphrag.search.context import SYSTEM
from graphrag.search.engine import Retriever
from graphrag.search.strategies import get_strategy

MEASURED_STRATEGIES = (
    "dense-raw",
    "hybrid-pruned",
    "graph-light",
    "graph-pruned",
    "hybrid-tuned-pruned",
    "hybrid-metadata-pruned",
    "graph-source",
    "graph-source-pruned",
)


def prompt_digest(result) -> str:
    prompt = f"Question: {result.query}\nArticles:\n{result.context}"
    return hashlib.sha256((SYSTEM + prompt).encode()).hexdigest()


def provider_digest(settings: Settings) -> str:
    return hashlib.sha256(settings.base_url.encode()).hexdigest()


async def measured_answer(gateway, result) -> dict:
    for attempt in range(4):
        try:
            return await gateway.answer(result)
        except GatewayRateLimited as error:
            if attempt == 3:
                raise
            print(f"Gateway limit. Resuming in {error.retry_after} seconds", flush=True)
            await sleep(error.retry_after)
    raise AssertionError("Unreachable retry state")


async def measure(settings: Settings) -> dict:
    engine = Retriever(settings)
    rows = read_json(settings.data_dir / "raw/MultiHopRAG.json")
    test = set(read_json(settings.index_dir / "split.json")["test"])
    kinds = ("inference_query", "comparison_query", "temporal_query", "null_query")
    sample = [
        next(row for row in rows if row["question_type"] == kind and row["query"] in test)
        for kind in kinds
    ]
    path = settings.artifacts_dir / "generation-costs.json"
    previous = read_json(path) if path.exists() else {}
    reusable = (
        previous.get("model") == settings.model
        and previous.get("provider_sha256") == provider_digest(settings)
        and previous.get("index_signature") == engine.signature
    )
    saved = {(row["strategy"], row["query"]): row for row in previous.get("records", [])}
    order = [(name, row["query"]) for row in sample for name in MEASURED_STRATEGIES]
    gateway = Gateway(settings)
    records, calls = [], 0
    try:
        for row in sample:
            for name in MEASURED_STRATEGIES:
                result = engine.search(row["query"], get_strategy(name))
                fingerprint = prompt_digest(result)
                cached = saved.get((name, row["query"]), {})
                if reusable and cached.get("prompt_sha256") == fingerprint and cached.get("usage"):
                    record = cached
                    print(f"Saved measurement: {name} / {row['question_type']}", flush=True)
                else:
                    answer = await measured_answer(gateway, result)
                    calls += 1
                    record = {
                        "strategy": name,
                        "question_type": row["question_type"],
                        "query": row["query"],
                        "prompt_sha256": fingerprint,
                        "estimated_prompt_tokens": engine.context.estimated_prompt_tokens(
                            row["query"], result.context
                        ),
                        **answer,
                    }
                    print(
                        f"Measured {name} / {row['question_type']}: {answer['usage']}", flush=True
                    )
                records.append(record)
                saved[(name, row["query"])] = record
                write_json(
                    path,
                    {
                        "selection": "First test question of each type in dataset order.",
                        "model": settings.model,
                        "provider_sha256": provider_digest(settings),
                        "index_signature": engine.signature,
                        "sample_size_per_strategy": 4,
                        "queries": [item["query"] for item in sample],
                        "scope": "Live token measurement on four test questions.",
                        "records": [saved[key] for key in order if key in saved],
                        "complete": len(records) == len(order),
                    },
                )
    finally:
        await gateway.close()
        engine.vectors.client.close()
    return {"records": len(records), "new_calls": calls, "path": str(path)}
