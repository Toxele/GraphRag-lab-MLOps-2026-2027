import sqlite3
from collections import defaultdict
from pathlib import Path

from graphrag.domain import Article
from graphrag.infrastructure.graph import normalize


class SourceIndex:
    def __init__(self, by_source: dict[str, set[int]]) -> None:
        self.by_source = by_source

    @classmethod
    def from_graph(cls, path: Path):
        by_source = defaultdict(set)
        with sqlite3.connect(path) as db:
            for label, article in db.execute(
                "SELECT n.label,e.article_id FROM edges e JOIN nodes n ON e.target=n.id "
                "WHERE e.relation='PUBLISHED_BY'"
            ):
                by_source[label].add(article)
        return cls(dict(by_source))

    @classmethod
    def from_articles(cls, articles: list[Article]):
        by_source = defaultdict(set)
        for article in articles:
            by_source[article.source].add(article.id)
        return cls(dict(by_source))

    def match(self, query: str) -> tuple[dict[int, float], dict[int, list[dict]]]:
        normalized = " " + normalize(query) + " "
        scores, paths = {}, defaultdict(list)
        for source, articles in sorted(self.by_source.items()):
            name = normalize(source)
            if not name or " " + name + " " not in normalized:
                continue
            for article in sorted(articles):
                scores[article] = 1.0
                paths[article].append(
                    {
                        "query_source": True,
                        "source": source,
                        "source_node": "SOURCE:" + name,
                        "target_article": article,
                    }
                )
        return scores, dict(paths)
