import sqlite3

import spacy

from graphrag.domain import Article
from graphrag.infrastructure.graph import GraphExpansion, KnowledgeGraph, normalize
from graphrag.infrastructure.source_index import SourceIndex


def test_graph_has_provenance_and_multihop_article_links(tmp_path):
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    ruler = nlp.add_pipe("entity_ruler")
    ruler.add_patterns([{"label": "ORG", "pattern": name} for name in ("Acme", "Beta")])
    corpus = [
        Article(
            id=i,
            title=f"Article {i}",
            body=body,
            url=f"https://example.com/{i}",
            source="News",
            published_at="2023-01-01",
            category="business",
        )
        for i, body in enumerate(("Acme bought Beta.", "Acme expanded.", "Beta grew."))
    ]
    graph = KnowledgeGraph(tmp_path / "graph.sqlite")
    stats = graph.build(corpus, nlp)
    assert stats["unique_entities"] == 2
    assert stats["llm_index_input_tokens"] == 0
    with sqlite3.connect(graph.path) as db:
        evidence = db.execute("SELECT evidence FROM edges WHERE relation='CO_OCCURS'").fetchone()[0]
        assert "bought" in evidence
    scores, paths = GraphExpansion(graph).expand("Acme", [0])
    assert 1 in scores and paths[1][0]["seed_article"] == 0
    assert stats["raw_entity_mentions"] > stats["unique_entities"]
    assert normalize("Acme\u2019s") == "acme"
    focused = graph.focus("Acme")
    assert focused["center"] == "entity:acme"
    assert any(node["kind"] == "ARTICLE" for node in focused["nodes"])
    assert graph.focus("missing entity") == {"nodes": [], "edges": []}
    graph_sources = SourceIndex.from_graph(graph.path)
    metadata_sources = SourceIndex.from_articles(corpus)
    assert graph_sources.match("Reported by News") == metadata_sources.match("Reported by News")
    scores, source_paths = graph_sources.match("Reported by News")
    assert set(scores) == {0, 1, 2}
    assert source_paths[0][0]["source_node"] == "SOURCE:news"
    assert graph_sources.match("newspaper") == ({}, {})
