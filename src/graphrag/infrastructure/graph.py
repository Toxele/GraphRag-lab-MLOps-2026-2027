import itertools
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from graphrag.domain import Article


def normalize(value: str) -> str:
    value = re.sub(r"[\u2019']s\b", "", value.casefold())
    return " ".join(re.findall(r"\w+", value))


class KnowledgeGraph:
    def __init__(self, path: Path) -> None:
        self.path = path

    def build(self, corpus: list[Article], nlp) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.executescript("""
                DROP TABLE IF EXISTS nodes; DROP TABLE IF EXISTS edges;
                CREATE TABLE nodes(id TEXT PRIMARY KEY, kind TEXT, label TEXT, article_id INTEGER);
                CREATE TABLE edges(source TEXT, target TEXT, relation TEXT, article_id INTEGER,
                                   evidence TEXT,
                    UNIQUE(source,target,relation,article_id,evidence));
                CREATE INDEX edge_source ON edges(source);
                CREATE INDEX edge_target ON edges(target);
            """)

            def node(identifier, kind, label, article_id=None):
                db.execute(
                    "INSERT OR IGNORE INTO nodes VALUES(?,?,?,?)",
                    (identifier, kind, label, article_id),
                )

            def edge(source, target, relation, article_id, evidence=""):
                db.execute(
                    "INSERT OR IGNORE INTO edges VALUES(?,?,?,?,?)",
                    (source, target, relation, article_id, evidence),
                )

            mentions = 0
            documents = nlp.pipe((a.title + ". " + a.body for a in corpus), batch_size=8)
            for article, document in zip(corpus, documents, strict=True):
                article_node = f"article:{article.id}"
                node(article_node, "ARTICLE", article.title, article.id)
                for kind, value, relation in (
                    ("SOURCE", article.source, "PUBLISHED_BY"),
                    ("DATE", article.published_at[:10], "PUBLISHED_AT"),
                    ("CATEGORY", article.category, "IN_CATEGORY"),
                ):
                    key = f"{kind}:{normalize(value)}"
                    node(key, kind, value)
                    edge(article_node, key, relation, article.id)
                for sentence in document.sents:
                    entities = {}
                    for entity in sentence.ents:
                        if entity.label_ not in {"PERSON", "ORG", "GPE", "EVENT", "PRODUCT", "LOC"}:
                            continue
                        name = normalize(entity.text)
                        if len(name) < 3 or len(name) > 100:
                            continue
                        key = f"entity:{name}"
                        node(key, entity.label_, entity.text)
                        edge(article_node, key, "MENTIONS", article.id)
                        entities[key] = entity.text
                        mentions += 1
                    for left, right in itertools.combinations(sorted(entities)[:12], 2):
                        edge(left, right, "CO_OCCURS", article.id, sentence.text[:700])
                if article.id % 100 == 0:
                    print(f"Graph: {article.id + 1}/{len(corpus)} articles", flush=True)
            stats = {
                "nodes": db.execute("SELECT count(*) FROM nodes").fetchone()[0],
                "edges": db.execute("SELECT count(*) FROM edges").fetchone()[0],
                "raw_entity_mentions": mentions,
                "unique_entities": db.execute(
                    "SELECT count(*) FROM nodes WHERE id LIKE 'entity:%'"
                ).fetchone()[0],
                "llm_index_input_tokens": 0,
                "llm_index_output_tokens": 0,
                "entity_extractor": "en_core_web_sm",
                "relation": "sentence co-occurrence",
                "deduplication": "casefold + punctuation + possessive normalization",
            }
        return stats

    def incidence(self) -> tuple[dict[int, set[str]], dict[str, set[int]]]:
        by_article, by_entity = defaultdict(set), defaultdict(set)
        with sqlite3.connect(self.path) as db:
            for article_id, entity in db.execute(
                "SELECT article_id,target FROM edges WHERE relation='MENTIONS'"
            ):
                by_article[article_id].add(entity)
                by_entity[entity].add(article_id)
        return dict(by_article), dict(by_entity)

    def sample(self, limit: int = 150) -> dict:
        with sqlite3.connect(self.path) as db:
            rows = db.execute(
                """SELECT source,target,relation,article_id,evidence FROM (
                    SELECT *, row_number() OVER (
                        PARTITION BY article_id ORDER BY length(evidence) DESC
                    ) AS position FROM edges WHERE relation='CO_OCCURS'
                ) WHERE position <= 2 ORDER BY article_id LIMIT ?""",
                (limit,),
            ).fetchall()
            mentions = {
                (f"article:{row[3]}", key, "MENTIONS", row[3], "")
                for row in rows
                for key in row[:2]
            }
            rows += sorted(mentions)
            keys = {key for row in rows for key in row[:2]}
            nodes = [
                {"id": row[0], "kind": row[1], "label": row[2]}
                for row in db.execute("SELECT id,kind,label FROM nodes")
                if row[0] in keys
            ]
        return {
            "nodes": nodes,
            "edges": [
                {
                    "source": r[0],
                    "target": r[1],
                    "relation": r[2],
                    "article_id": r[3],
                    "evidence": r[4],
                }
                for r in rows
            ],
        }

    def export(self, destination: Path) -> None:
        graph = nx.MultiDiGraph()
        with sqlite3.connect(self.path) as db:
            for key, kind, label, article in db.execute("SELECT * FROM nodes"):
                graph.add_node(
                    key, kind=kind, label=label, article_id=article if article is not None else -1
                )
            for source, target, relation, article, evidence in db.execute("SELECT * FROM edges"):
                graph.add_edge(
                    source, target, relation=relation, article_id=article, evidence=evidence
                )
        nx.write_graphml(graph, destination)

    def focus(self, entity: str, limit: int = 24) -> dict:
        key = "entity:" + normalize(entity)
        with sqlite3.connect(self.path) as db:
            matches = db.execute(
                "SELECT id FROM nodes WHERE id LIKE 'entity:%' AND instr(id,?) > 0 "
                "ORDER BY length(id),id LIMIT 1",
                (key.removeprefix("entity:"),),
            ).fetchall()
            if not matches:
                return {"nodes": [], "edges": []}
            key = matches[0][0]
            rows = db.execute(
                "SELECT source,target,relation,article_id,evidence FROM edges "
                "WHERE relation='MENTIONS' AND target=? ORDER BY article_id LIMIT ?",
                (key, limit),
            ).fetchall()
            evidence = db.execute(
                "SELECT source,target,relation,article_id,evidence FROM edges "
                "WHERE relation='CO_OCCURS' AND (source=? OR target=?) LIMIT 12",
                (key, key),
            ).fetchall()
            rows += evidence
            keys = {value for row in rows for value in row[:2]}
            nodes = [
                {"id": row[0], "kind": row[1], "label": row[2]}
                for row in db.execute("SELECT id,kind,label FROM nodes")
                if row[0] in keys
            ]
        return {
            "center": key,
            "nodes": nodes,
            "edges": [
                {
                    "source": row[0],
                    "target": row[1],
                    "relation": row[2],
                    "article_id": row[3],
                    "evidence": row[4],
                }
                for row in rows
            ],
        }


class GraphExpansion:
    def __init__(self, graph: KnowledgeGraph) -> None:
        self.by_article, self.by_entity = graph.incidence()
        self.total = len(self.by_article)

    def expand(
        self, query: str, seeds: list[int]
    ) -> tuple[dict[int, float], dict[int, list[dict]]]:
        scores, paths = Counter(), defaultdict(list)
        normalized = " " + normalize(query) + " "
        matched = {
            key for key in self.by_entity if " " + key.removeprefix("entity:") + " " in normalized
        }
        for rank, seed in enumerate(seeds[:6]):
            for entity in self.by_article.get(seed, set()):
                neighbors = self.by_entity[entity]
                if len(neighbors) > 60 or len(neighbors) < 2:
                    continue
                weight = math.log1p(self.total / len(neighbors)) / (rank + 2)
                if entity in matched:
                    weight *= 2
                for target in neighbors:
                    if target != seed:
                        scores[target] += weight / math.sqrt(len(neighbors))
                        if len(paths[target]) < 3:
                            paths[target].append(
                                {"seed_article": seed, "entity": entity, "target_article": target}
                            )
        maximum = max(scores.values(), default=1)
        return {key: value / maximum for key, value in scores.items()}, dict(paths)
