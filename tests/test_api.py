import httpx
import pytest

from graphrag.interfaces.api import app


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/", "text/html"),
        ("/static/app.js", "javascript"),
        ("/static/style.css", "text/css"),
        ("/strategies", "text/html"),
        ("/static/client.js", "javascript"),
        ("/static/results.js", "javascript"),
        ("/static/graph/view.js", "javascript"),
    ],
)
async def test_web_assets(path, content_type):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get(path)
    assert response.status_code == 200
    assert content_type in response.headers["content-type"]
    assert response.content


@pytest.mark.parametrize(
    "payload", [{"query": "   "}, {"query": "question", "strategy": "missing"}]
)
async def test_search_rejects_invalid_request(payload):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/api/v1/search", json=payload)
    assert response.status_code == 422


async def test_catalog_preserves_research_variants_and_limits_demo():
    from graphrag.interfaces.strategy_catalog import DEMO_STRATEGIES
    from graphrag.search.strategies import strategies

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/v1/strategies")
    assert response.status_code == 200
    rows = response.json()["strategies"]
    assert len(rows) == 18
    assert {row["name"] for row in rows if row["demo"]} == set(DEMO_STRATEGIES)
    assert len(DEMO_STRATEGIES) == 4
    assert {row["name"]: row["config"] for row in rows} == {
        row.name: row.model_dump() for row in strategies()
    }
    assert all(row["description"] for row in rows)


async def test_examples_offer_only_demo_strategies(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from graphrag.infrastructure.data import write_json

    questions = [
        {"question_type": kind, "query": query}
        for kind, query in (
            ("inference_query", "Inference question"),
            (
                "comparison_query",
                "Does the TechCrunch article report on layoffs at Starz, example?",
            ),
            ("temporal_query", "Temporal question"),
            ("null_query", "Null question"),
        )
    ]
    write_json(tmp_path / "raw/MultiHopRAG.json", questions)
    write_json(tmp_path / "index/split.json", {"test": [q["query"] for q in questions]})
    monkeypatch.setattr(
        app.state,
        "settings",
        SimpleNamespace(data_dir=tmp_path, index_dir=tmp_path / "index"),
        raising=False,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        result = (await client.get("/api/v1/examples")).json()
    assert len(result["strategies"]) == 4
    assert [row["name"] for row in result["strategy_details"]] == result["strategies"]
    assert result["default_strategy"] == "graph-source"


async def test_article_metadata_does_not_download_entire_body(monkeypatch):
    from types import SimpleNamespace

    from graphrag.domain import Article

    record = Article(
        id=0,
        title="A",
        body="Full article",
        source="News",
        url="https://example.com/a",
        category="news",
        published_at="2023-01-01",
    )
    monkeypatch.setattr(app.state, "retriever", SimpleNamespace(corpus=[record]), raising=False)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/api/v1/articles/0")
        assert response.json() == record.model_dump(exclude={"body"})
        assert (await client.get("/api/v1/articles/-1")).status_code == 404
        assert (await client.get("/api/v1/articles/1")).status_code == 404


@pytest.mark.parametrize("limit", [0, 25])
async def test_graph_rejects_invalid_fragment_size(limit):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.get(f"/api/v1/graph?limit={limit}")).status_code == 422
