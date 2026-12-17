from types import SimpleNamespace

import pytest

from graphrag.config import Settings
from graphrag.domain import SearchResult
from graphrag.infrastructure.data import read_json, write_json
from graphrag.pipelines import sampling


@pytest.mark.asyncio
async def test_measurement_reuses_only_matching_prompt(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts")
    kinds = ("inference_query", "comparison_query", "temporal_query", "null_query")
    rows = [{"query": kind, "question_type": kind} for kind in kinds]
    write_json(settings.data_dir / "raw/MultiHopRAG.json", rows)
    write_json(settings.index_dir / "split.json", {"test": list(kinds)})

    class Engine:
        signature = "test-index"
        context = SimpleNamespace(estimated_prompt_tokens=lambda query, context: 10)
        vectors = SimpleNamespace(client=SimpleNamespace(close=lambda: None))

        def search(self, query, strategy):
            return SearchResult(
                query=query,
                strategy=strategy.name,
                hits=[],
                context=query + strategy.name,
                context_tokens=10,
            )

    calls = []

    class Client:
        async def answer(self, result):
            calls.append(result.query)
            return {"answer": "ok", "usage": {"prompt_tokens": 10}}

        async def close(self):
            pass

    engine = Engine()
    records = []
    for row in rows:
        for name in sampling.MEASURED_STRATEGIES:
            result = engine.search(row["query"], sampling.get_strategy(name))
            records.append(
                {
                    "query": row["query"],
                    "strategy": name,
                    "prompt_sha256": sampling.prompt_digest(result),
                    "usage": {"prompt_tokens": 10},
                }
            )
    records[0]["prompt_sha256"] = "old-prompt"
    path = settings.artifacts_dir / "generation-costs.json"
    write_json(
        path,
        {
            "model": settings.model,
            "provider_sha256": sampling.provider_digest(settings),
            "index_signature": engine.signature,
            "records": records,
        },
    )
    monkeypatch.setattr(sampling, "Retriever", lambda settings: engine)
    monkeypatch.setattr(sampling, "Gateway", lambda settings: Client())
    result = await sampling.measure(settings)
    assert result["records"] == 4 * len(sampling.MEASURED_STRATEGIES)
    assert result["new_calls"] == 1
    assert len(calls) == 1
    assert len(read_json(path)["records"]) == 4 * len(sampling.MEASURED_STRATEGIES)
    repeated = await sampling.measure(settings)
    assert repeated["new_calls"] == 0
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_measurement_waits_and_retries_gateway_limit(monkeypatch):
    from graphrag.infrastructure.gateway import GatewayRateLimited

    pauses = []

    async def pause(seconds):
        pauses.append(seconds)

    class LimitedClient:
        calls = 0

        async def answer(self, result):
            self.calls += 1
            if self.calls == 1:
                raise GatewayRateLimited("quota", retry_after=3)
            return {"answer": "ok"}

    monkeypatch.setattr(sampling, "sleep", pause)
    client = LimitedClient()
    assert await sampling.measured_answer(client, None) == {"answer": "ok"}
    assert client.calls == 2
    assert pauses == [3]


@pytest.mark.asyncio
async def test_measurement_stops_after_bounded_retries(monkeypatch):
    from graphrag.infrastructure.gateway import GatewayRateLimited

    async def pause(seconds):
        pass

    class LimitedClient:
        calls = 0

        async def answer(self, result):
            self.calls += 1
            raise GatewayRateLimited("quota", retry_after=1)

    monkeypatch.setattr(sampling, "sleep", pause)
    client = LimitedClient()
    with pytest.raises(GatewayRateLimited):
        await sampling.measured_answer(client, None)
    assert client.calls == 4
