import math
from collections import defaultdict

from graphrag.infrastructure.graph import normalize
from graphrag.search.context import content_terms


class QueryGraphExpansion:
    def __init__(self, by_entity: dict[str, set[int]], article_count: int) -> None:
        self.by_entity = by_entity
        self.prefixes = defaultdict(list)
        self.weights = {}
        for key, neighbors in sorted(by_entity.items()):
            if not 2 <= len(neighbors) <= 60:
                continue
            name = key.removeprefix("entity:")
            self.prefixes[name.split()[0]].append(key)
            self.weights[key] = math.log1p(article_count / len(neighbors)) * math.sqrt(
                len(set(content_terms(name)))
            )

    def expand(self, query: str) -> tuple[dict[int, float], dict[int, list[dict]]]:
        normalized = " " + normalize(query) + " "
        candidates = {key for word in normalized.split() for key in self.prefixes.get(word, [])}
        scores, paths = defaultdict(float), defaultdict(list)
        for key in sorted(candidates):
            if " " + key.removeprefix("entity:") + " " not in normalized:
                continue
            for target in sorted(self.by_entity[key]):
                scores[target] += self.weights[key]
                if len(paths[target]) < 3:
                    paths[target].append(
                        {"query_entity": True, "entity": key, "target_article": target}
                    )
        maximum = max(scores.values(), default=1) or 1
        return {key: value / maximum for key, value in scores.items()}, dict(paths)


def protect_prefix(original: list[int], reranked: list[int], count: int) -> list[int]:
    prefix = original[:count]
    selected = set(prefix)
    return prefix + [key for key in reranked if key not in selected]
