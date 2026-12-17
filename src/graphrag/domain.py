from typing import Literal

from pydantic import BaseModel, Field


class Article(BaseModel):
    id: int
    title: str
    body: str
    url: str
    source: str
    published_at: str
    category: str


class Chunk(BaseModel):
    id: int
    article_id: int
    text: str


class Strategy(BaseModel):
    name: str
    mode: str = "hybrid"
    k: int = 10
    candidate_limit: int = 60
    graph_weight: float = Field(default=0.0, ge=0)
    graph_mode: Literal["expansion", "query"] = "expansion"
    source_weight: float = Field(default=0.0, ge=0)
    source_mode: Literal["graph", "metadata"] = "graph"
    protected_hits: int = Field(default=0, ge=0)
    rrf_constant: int = Field(default=60, ge=1)
    lexical_weight: float = Field(default=1.0, ge=0)
    context_tokens: int = 1800
    compress: bool = True
    abstain: bool = False


class Hit(BaseModel):
    article_id: int
    score: float
    title: str
    url: str
    published_at: str
    source: str = ""
    evidence: str
    graph_paths: list[dict] = Field(default_factory=list)


class SearchResult(BaseModel):
    query: str
    strategy: str
    hits: list[Hit]
    context: str
    context_tokens: int
    abstained: bool = False
    confidence: float = 0
    latency_ms: float = 0
