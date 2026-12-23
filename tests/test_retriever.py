from qdrant_client import QdrantClient

from src.ingest import Chunk, index
from src.retriever import retrieve


def test_retrieve_returns_nearest_chunk_first():
    chunks = [Chunk(chunk_id=f"p:p1:c{i}", paper_id="p", title="T", page=1, text=f"t{i}")
              for i in range(2)]
    qdrant = QdrantClient(":memory:")
    index(chunks, [[1.0, 0.0], [0.0, 1.0]], qdrant)
    hits = retrieve("q", qdrant, k=1, embed_fn=lambda _: [[0.0, 1.0]])
    assert hits[0][0].chunk_id == "p:p1:c1"
