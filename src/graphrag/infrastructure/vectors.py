import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from graphrag.config import Settings
from graphrag.domain import Article, Chunk


class VectorStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client = QdrantClient(url=settings.qdrant_url, timeout=60)
        self._model = None

    @property
    def model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(
                model_name=self.settings.embedding_model,
                cache_dir=str(self.settings.data_dir / "models"),
                threads=self.settings.embedding_threads,
            )
        return self._model

    def build(self, corpus: list[Article], chunks: list[Chunk]) -> dict:
        texts = [corpus[c.article_id].title + "\n" + c.text for c in chunks]
        cache = self.settings.index_dir / "chunk_vectors.npy"
        embeddings = []
        for position, vector in enumerate(self.model.passage_embed(texts, batch_size=32), 1):
            embeddings.append(vector)
            if position % 512 == 0:
                print(f"Embeddings: {position}/{len(texts)} chunks", flush=True)
        vectors = np.asarray(embeddings, dtype=np.float32)
        np.save(cache, vectors)
        if self.client.collection_exists(self.settings.collection):
            self.client.delete_collection(self.settings.collection)
        self.client.create_collection(
            self.settings.collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE, on_disk=True
            ),
        )
        for start in range(0, len(chunks), 128):
            points = [
                models.PointStruct(
                    id=c.id,
                    vector=vectors[c.id].tolist(),
                    payload={
                        "article_id": c.article_id,
                        "title": corpus[c.article_id].title,
                        "url": corpus[c.article_id].url,
                        "text": c.text,
                        "published_at": corpus[c.article_id].published_at,
                        "source": corpus[c.article_id].source,
                    },
                )
                for c in chunks[start : start + 128]
            ]
            self.client.upsert(self.settings.collection, points=points, wait=True)
        return {
            "collection": self.settings.collection,
            "points": len(chunks),
            "dimensions": vectors.shape[1],
            "embedding_model": self.settings.embedding_model,
            "embedding_words_processed": sum(len(t.split()) for t in texts),
            "embedding_api_tokens": 0,
            "embedding_compute": "local ONNX CPU",
        }

    def query_vector(self, query: str) -> list[float]:
        return next(self.model.query_embed([query])).tolist()

    def search(self, vector: list[float], limit: int = 100) -> list[tuple[int, float]]:
        points = self.client.query_points(
            self.settings.collection,
            query=vector,
            limit=limit,
            with_payload=False,
            search_params=models.SearchParams(exact=True),
        ).points
        return [(int(point.id), float(point.score)) for point in points]
