import os
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models


@pytest.mark.skipif(
    os.environ.get("RUN_QDRANT_INTEGRATION") != "1", reason="requires running Qdrant"
)
def test_real_qdrant_vector_and_payload_roundtrip():
    client = QdrantClient(url=os.environ.get("QDRANT_URL", "http://127.0.0.1:6333"))
    collection = "multihop_test_" + uuid4().hex
    client.create_collection(
        collection, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
    )
    try:
        client.upsert(
            collection,
            points=[
                models.PointStruct(id=1, vector=[1.0, 0.0], payload={"article_id": 7}),
                models.PointStruct(id=2, vector=[0.0, 1.0], payload={"article_id": 8}),
            ],
            wait=True,
        )
        result = client.query_points(
            collection,
            query=[1.0, 0.0],
            with_payload=True,
            search_params=models.SearchParams(exact=True),
        ).points
        assert result[0].id == 1
        assert result[0].payload["article_id"] == 7
    finally:
        client.delete_collection(collection)
        client.close()
