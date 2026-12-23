"""Return the chunks most similar to a question.

CLI:  python -m src.retriever "How is citation hallucination detected?" -k 6
"""
import argparse

from qdrant_client import QdrantClient

from src.arxiv_client import DATA_DIR
from src.ingest import COLLECTION, Chunk, embed


def retrieve(question: str, qdrant: QdrantClient, k: int = 6,
             embed_fn=embed) -> list[tuple[Chunk, float]]:
    vector = embed_fn([question])[0]
    hits = qdrant.query_points(COLLECTION, query=vector, limit=k).points
    return [(Chunk(**h.payload), h.score) for h in hits]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=6)
    args = parser.parse_args()

    qdrant = QdrantClient(path=str(DATA_DIR / "qdrant"))
    try:
        if not qdrant.collection_exists(COLLECTION):
            raise SystemExit("Nothing indexed. Run src.ingest first.")
        for chunk, score in retrieve(args.question, qdrant, args.k):
            line = f"\n{score:.3f}  {chunk.chunk_id}  {chunk.title}\n{chunk.text[:300]}..."
            print(line.encode("ascii", "replace").decode())
    finally:
        qdrant.close()


if __name__ == "__main__":
    main()
