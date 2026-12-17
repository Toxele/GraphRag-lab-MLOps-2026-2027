import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi import Query as QueryParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from graphrag.config import get_settings
from graphrag.domain import SearchResult
from graphrag.infrastructure.data import read_json
from graphrag.infrastructure.gateway import Gateway, GatewayRateLimited, GatewayUnavailable
from graphrag.infrastructure.graph import KnowledgeGraph
from graphrag.interfaces.strategy_catalog import (
    DEFAULT_STRATEGY,
    DEMO_STRATEGIES,
    catalog,
    demo_catalog,
)
from graphrag.search.engine import Retriever
from graphrag.search.strategies import get_strategy


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.retriever = await asyncio.to_thread(Retriever, settings)
    app.state.gateway = Gateway(settings)
    app.state.search_lock = asyncio.Lock()
    try:
        yield
    finally:
        await app.state.gateway.close()
        app.state.retriever.vectors.client.close()


app = FastAPI(title="MultiHop GraphRAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


class Query(BaseModel):
    query: str = Field(min_length=3, max_length=3000, pattern=r"\S")
    strategy: str = DEFAULT_STRATEGY


async def retrieve(payload: Query) -> SearchResult:
    try:
        strategy = get_strategy(payload.strategy)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    async with app.state.search_lock:
        return await asyncio.to_thread(app.state.retriever.search, payload.query, strategy)


@app.get("/healthz")
async def health():
    return {"status": "ok"}


@app.get("/api/v1/health")
async def dependencies():
    try:
        await asyncio.to_thread(
            app.state.retriever.vectors.client.get_collection, app.state.settings.collection
        )
    except (httpx.HTTPError, OSError, ResponseHandlingException, UnexpectedResponse) as error:
        raise HTTPException(503, "Qdrant unavailable") from error
    return {
        "qdrant": "ok",
        "index": app.state.retriever.signature,
        "llm_configured": bool(app.state.settings.api_key.get_secret_value()),
    }


@app.post("/api/v1/search", response_model=SearchResult)
async def search(payload: Query):
    return await retrieve(payload)


@app.post("/api/v1/ask")
async def ask(payload: Query):
    result = await retrieve(payload)
    try:
        answer = await app.state.gateway.answer(result)
    except ValueError as error:
        raise HTTPException(503, str(error)) from error
    except GatewayRateLimited as error:
        raise HTTPException(
            429, str(error), headers={"Retry-After": str(error.retry_after)}
        ) from error
    except (httpx.HTTPError, GatewayUnavailable) as error:
        raise HTTPException(502, "LLM gateway unavailable") from error
    return {**answer, "retrieval": result.model_dump()}


@app.get("/api/v1/graph")
async def graph(entity: str | None = None, limit: int = QueryParam(default=12, ge=1, le=24)):
    settings = app.state.settings
    store = KnowledgeGraph(settings.index_dir / "graph.sqlite")
    if entity:
        return await asyncio.to_thread(store.focus, entity[:100], limit)
    return await asyncio.to_thread(store.sample, 24)


@app.get("/api/v1/manifest")
async def manifest():
    return read_json(app.state.settings.index_dir / "manifest.json")


@app.get("/api/v1/graph/download", response_class=FileResponse)
async def download_graph():
    return FileResponse(
        app.state.settings.index_dir / "graph.graphml",
        media_type="application/graphml+xml",
        filename="multihop.graphml",
    )


@app.get("/api/v1/examples")
async def examples():
    settings = app.state.settings
    rows = read_json(settings.data_dir / "raw/MultiHopRAG.json")
    split = read_json(settings.index_dir / "split.json")
    test = set(split["test"])
    result = []
    for kind in ("inference_query", "comparison_query", "temporal_query", "null_query"):
        row = next(row for row in rows if row["question_type"] == kind and row["query"] in test)
        if kind == "comparison_query":
            row = next(
                row
                for row in rows
                if row["query"] in test
                and row["query"].startswith(
                    "Does the TechCrunch article report on layoffs at Starz,"
                )
            )
        result.append({"type": kind, "query": row["query"]})
    return {
        "examples": result,
        "strategies": list(DEMO_STRATEGIES),
        "strategy_details": demo_catalog(),
        "default_strategy": DEFAULT_STRATEGY,
    }


@app.get("/api/v1/strategies")
async def strategy_catalog():
    return {"strategies": catalog(), "default_strategy": DEFAULT_STRATEGY}


@app.get("/api/v1/articles/{article_id}")
async def article(article_id: int):
    corpus = app.state.retriever.corpus
    if not 0 <= article_id < len(corpus):
        raise HTTPException(404, "Article not found")
    return corpus[article_id].model_dump(exclude={"body"})


@app.get("/strategies", response_class=FileResponse)
async def strategy_page():
    return FileResponse(Path(__file__).parent / "static/strategies.html")


@app.get("/", response_class=FileResponse)
async def ui():
    return FileResponse(Path(__file__).parent / "static/index.html")


@app.get("/report", response_class=FileResponse)
async def report():
    path = Path("reports/generated/report.html")
    if not path.exists():
        raise HTTPException(404, "Run graphrag report")
    return FileResponse(path, media_type="text/html")
