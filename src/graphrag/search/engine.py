import hashlib
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
from rank_bm25 import BM25Okapi

from graphrag.config import Settings
from graphrag.domain import Article, Chunk, Hit, SearchResult, Strategy
from graphrag.infrastructure.data import read_json, tokens, write_json
from graphrag.infrastructure.graph import GraphExpansion, KnowledgeGraph
from graphrag.infrastructure.source_index import SourceIndex
from graphrag.infrastructure.vectors import VectorStore
from graphrag.search.context import ContextBuilder
from graphrag.search.query_graph import QueryGraphExpansion, protect_prefix


def rrf(rankings: list[list[int]], constant: int = 60) -> dict[int, float]:
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, identifier in enumerate(dict.fromkeys(ranking)):
            scores[identifier] += 1 / (constant + rank + 1)
    return dict(scores)


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.corpus = [
            Article.model_validate(row) for row in read_json(settings.index_dir / "articles.json")
        ]
        self.chunks = [
            Chunk.model_validate(row) for row in read_json(settings.index_dir / "chunks.json")
        ]
        self.parts = defaultdict(list)
        for chunk in self.chunks:
            self.parts[chunk.article_id].append(chunk)
        self.bm25 = BM25Okapi(
            [
                tokens(
                    self.corpus[c.article_id].title
                    + " "
                    + self.corpus[c.article_id].source
                    + " "
                    + datetime.fromisoformat(self.corpus[c.article_id].published_at).strftime(
                        "%B %d %Y"
                    )
                    + " "
                    + c.text
                )
                for c in self.chunks
            ]
        )
        self.vectors = VectorStore(settings)
        self.graph = GraphExpansion(KnowledgeGraph(settings.index_dir / "graph.sqlite"))
        self.query_graph = QueryGraphExpansion(self.graph.by_entity, len(self.corpus))
        self.source_graph = SourceIndex.from_graph(settings.index_dir / "graph.sqlite")
        self.source_metadata = SourceIndex.from_articles(self.corpus)
        self.context = ContextBuilder()
        manifest = read_json(settings.index_dir / "manifest.json")
        self.signature = hashlib.sha256(str(manifest).encode()).hexdigest()[:16]
        self.feature_cache = settings.artifacts_dir / "retrieval-cache" / self.signature
        self.threshold = 0.0
        calibration = settings.index_dir / "calibration.json"
        if calibration.exists():
            value = read_json(calibration)
            if value.get("index_signature") == self.signature:
                self.threshold = value["threshold"]

    def _aggregate(self, ranked: list[tuple[int, float]]) -> list[int]:
        return list(dict.fromkeys(self.chunks[key].article_id for key, _ in ranked))

    def features(self, query: str, vector: list[float] | None = None) -> dict:
        cache = self.feature_cache / (hashlib.sha256(query.encode()).hexdigest() + ".json")
        if cache.exists():
            return read_json(cache)
        dense = self.vectors.search(
            vector if vector is not None else self.vectors.query_vector(query), 160
        )
        lexical_scores = self.bm25.get_scores(tokens(query))
        lexical = [
            (int(i), float(lexical_scores[i]))
            for i in np.argsort(-lexical_scores, kind="stable")[:160]
            if lexical_scores[i] > 0
        ]
        dense_docs, lexical_docs = self._aggregate(dense), self._aggregate(lexical)
        query_terms = set(tokens(query))
        best_dense = dense[0][1] if dense else 0
        best_lex = lexical[0][1] if lexical else 0
        overlap = len(set(dense_docs[:5]) & set(lexical_docs[:5])) / 5
        confidence = best_dense * 0.7 + min(best_lex / 50, 1) * 0.2 + overlap * 0.1
        result = {
            "dense": dense,
            "lexical": lexical,
            "confidence": confidence,
            "query_terms": len(query_terms),
        }
        write_json(cache, result)
        return result

    def rank(
        self, query: str, strategy: Strategy, features: dict
    ) -> tuple[list[int], dict[int, float], dict[int, list[dict]]]:
        dense = self._aggregate(features["dense"])
        lexical = self._aggregate(features["lexical"])
        if strategy.mode == "dense":
            scores = rrf([dense], strategy.rrf_constant)
        elif strategy.mode == "bm25":
            scores = rrf([lexical], strategy.rrf_constant)
        else:
            scores = rrf([dense], strategy.rrf_constant)
            for key, value in rrf([lexical], strategy.rrf_constant).items():
                scores[key] = scores.get(key, 0) + strategy.lexical_weight * value
        maximum = max(scores.values(), default=1)
        scores = {key: value / maximum for key, value in scores.items()}
        seeds = sorted(scores, key=lambda key: (-scores[key], key))
        paths = {}
        if strategy.graph_weight:
            expansion, paths = (
                self.query_graph.expand(query)
                if strategy.graph_mode == "query"
                else self.graph.expand(query, seeds)
            )
            for key, value in expansion.items():
                scores[key] = scores.get(key, 0) + strategy.graph_weight * value
        if strategy.source_weight:
            index = self.source_graph if strategy.source_mode == "graph" else self.source_metadata
            source_scores, source_paths = index.match(query)
            for key, value in source_scores.items():
                scores[key] = scores.get(key, 0) + strategy.source_weight * value
                if strategy.source_mode == "graph":
                    paths.setdefault(key, []).extend(source_paths[key])
        ordered = sorted(scores, key=lambda key: (-scores[key], key))
        ordered = protect_prefix(seeds, ordered, min(strategy.protected_hits, strategy.k))
        return ordered[: strategy.candidate_limit], scores, paths

    def search(self, query: str, strategy: Strategy, features: dict | None = None) -> SearchResult:
        started = time.perf_counter()
        features = features or self.features(query)
        ordered, scores, paths = self.rank(query, strategy, features)
        abstained = strategy.abstain and features["confidence"] < self.threshold
        hits = []
        if not abstained:
            for key in ordered[: strategy.k]:
                article = self.corpus[key]
                evidence = self.context.excerpt(
                    query,
                    article.body,
                    max(20, strategy.context_tokens // strategy.k - 40),
                    strategy.compress,
                    article.source,
                )
                hits.append(
                    Hit(
                        article_id=key,
                        score=scores[key],
                        title=article.title,
                        url=article.url,
                        published_at=article.published_at,
                        source=article.source,
                        evidence=evidence,
                        graph_paths=paths.get(key, []),
                    )
                )
        context = self.context.build(query, hits, strategy.context_tokens)
        return SearchResult(
            query=query,
            strategy=strategy.name,
            hits=hits,
            context=context,
            context_tokens=self.context.count(context),
            abstained=abstained,
            confidence=features["confidence"],
            latency_ms=(time.perf_counter() - started) * 1000,
        )
