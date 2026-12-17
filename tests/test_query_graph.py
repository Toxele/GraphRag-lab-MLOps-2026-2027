from types import SimpleNamespace

from graphrag.domain import Strategy
from graphrag.infrastructure.source_index import SourceIndex
from graphrag.search.engine import Retriever
from graphrag.search.query_graph import QueryGraphExpansion, protect_prefix


def test_query_entities_expand_only_matching_graph_neighbors():
    graph = QueryGraphExpansion(
        {"entity:acme": {0, 1}, "entity:beta": {1, 2}, "entity:singleton": {2}}, 3
    )
    scores, paths = graph.expand("What happened to Acme?")
    assert scores == {0: 1, 1: 1}
    assert paths[1] == [{"query_entity": True, "entity": "entity:acme", "target_article": 1}]
    assert graph.expand("Acmes expanded") == ({}, {})
    assert graph.expand("Singleton") == ({}, {})
    assert graph.expand("Unknown") == ({}, {})


def test_query_graph_ignores_hubs_and_handles_possessives():
    graph = QueryGraphExpansion({"entity:world": set(range(61)), "entity:acme": {0, 1}}, 61)
    assert graph.expand("world") == ({}, {})
    assert graph.expand("Acme's revenue")[0] == {0: 1, 1: 1}


def test_protected_prefix_retains_order_without_duplicates():
    assert protect_prefix([0, 1, 2], [2, 1, 0, 3], 1) == [0, 2, 1, 3]
    assert protect_prefix([0, 1, 2], [2, 1, 0, 3], 0) == [2, 1, 0, 3]


def test_query_graph_preserves_top_hit_and_has_hybrid_ablation():
    engine = Retriever.__new__(Retriever)
    engine.chunks = [SimpleNamespace(article_id=i) for i in range(3)]
    engine.query_graph = QueryGraphExpansion({"entity:acme": {1, 2}}, 3)
    features = {"dense": [(0, 0.9), (1, 0.8), (2, 0.7)], "lexical": [(0, 10), (1, 9), (2, 8)]}
    baseline = Strategy(name="baseline", rrf_constant=10)
    graph = baseline.model_copy(update={"graph_mode": "query", "graph_weight": 1})
    assert engine.rank("Acme", baseline, features)[0] == [0, 1, 2]
    assert engine.rank("Acme", graph, features)[0] == [1, 2, 0]
    locked = graph.model_copy(update={"protected_hits": 1})
    assert engine.rank("Acme", locked, features)[0] == [0, 1, 2]
    assert (
        engine.rank("Unknown", graph, features)[0] == engine.rank("Unknown", baseline, features)[0]
    )


def test_source_metadata_control_has_same_ranking_without_graph_paths():
    engine = Retriever.__new__(Retriever)
    engine.chunks = [SimpleNamespace(article_id=i) for i in range(3)]
    engine.source_graph = SourceIndex({"News": {1, 2}})
    engine.source_metadata = SourceIndex({"News": {1, 2}})
    features = {"dense": [(0, 0.9), (1, 0.8), (2, 0.7)], "lexical": [(0, 10), (1, 9), (2, 8)]}
    graph = Strategy(name="graph", rrf_constant=10, source_weight=0.8, protected_hits=1)
    control = graph.model_copy(update={"source_mode": "metadata"})
    graph_order, graph_scores, graph_paths = engine.rank("News", graph, features)
    control_order, control_scores, control_paths = engine.rank("News", control, features)
    assert graph_order == control_order
    assert graph_scores == control_scores
    assert graph_paths[1][0]["query_source"] is True
    assert control_paths == {}
