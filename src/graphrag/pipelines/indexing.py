import importlib
import time

import spacy

from graphrag.config import Settings
from graphrag.infrastructure.data import articles, chunks, digest, write_json
from graphrag.infrastructure.graph import KnowledgeGraph
from graphrag.infrastructure.vectors import VectorStore


def build(settings: Settings) -> dict:
    started = time.perf_counter()
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    source = settings.data_dir / "raw/corpus.json"
    corpus = articles(source)
    if len(corpus) != 609:
        raise ValueError("Expected the original 609-article corpus")
    parts = chunks(corpus, settings.chunk_words, settings.chunk_overlap)
    write_json(settings.index_dir / "articles.json", [a.model_dump() for a in corpus])
    write_json(settings.index_dir / "chunks.json", [c.model_dump() for c in parts])
    nlp = spacy.load(
        "en_core_web_sm", disable=["tagger", "parser", "lemmatizer", "attribute_ruler"]
    )
    nlp.add_pipe("sentencizer")
    graph = KnowledgeGraph(settings.index_dir / "graph.sqlite")
    stats = graph.build(corpus, nlp)
    del nlp
    graph.export(settings.index_dir / "graph.graphml")
    write_json(settings.index_dir / "graph-sample.json", graph.sample())
    stats.update(VectorStore(settings).build(corpus, parts))
    stats["model_files_sha256"] = {
        str(path.relative_to(settings.data_dir)): digest(path)
        for path in (settings.data_dir / "models").rglob("*.onnx")
    }
    stats.update(
        {
            "corpus_sha256": digest(source),
            "articles": len(corpus),
            "chunk_words": settings.chunk_words,
            "chunk_overlap": settings.chunk_overlap,
            "spacy_model_version": importlib.import_module("en_core_web_sm").__version__,
            "index_seconds": time.perf_counter() - started,
        }
    )
    write_json(settings.index_dir / "manifest.json", stats)
    return stats
