import hashlib
import json
import random
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from graphrag.domain import Article, Chunk


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    ) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    try:
        for attempt in range(6):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def articles(path: Path) -> list[Article]:
    records = read_json(path)
    return [
        Article(
            id=i,
            title=row["title"],
            body=row["body"],
            url=row["url"],
            source=row.get("source", ""),
            published_at=row.get("published_at", ""),
            category=row.get("category", ""),
        )
        for i, row in enumerate(records)
    ]


def chunks(corpus: list[Article], size: int, overlap: int) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Need 0 <= overlap < size")
    result = []
    for article in corpus:
        words = article.body.split()
        for start in range(0, len(words), size - overlap):
            result.append(
                Chunk(
                    id=len(result),
                    article_id=article.id,
                    text=" ".join(words[start : start + size]),
                )
            )
            if start + size >= len(words):
                break
    return result


def split_queries(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["question_type"]].append(row)
    result = {"dev": [], "test": []}
    for kind in sorted(groups):
        ordered = sorted(groups[kind], key=lambda row: row["query"])
        random.Random(seed).shuffle(ordered)
        cutoff = max(1, round(len(ordered) * 0.2))
        result["dev"].extend(ordered[:cutoff])
        result["test"].extend(ordered[cutoff:])
    return result


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
