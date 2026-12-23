"""Build an index from uploaded PDFs or from an arXiv search."""
from pathlib import Path

from qdrant_client import QdrantClient

from src import arxiv_client, drafter, ingest


def papers_from_uploads(files: list[tuple[str, str]]) -> list[arxiv_client.Paper]:
    """files = (file name, path on disk)."""
    return [arxiv_client.Paper(paper_id=f"upload{i}", title=Path(name).stem, authors=[],
                               abstract="", published="", pdf_url="", pdf_path=path)
            for i, (name, path) in enumerate(files, 1)]


def papers_from_arxiv(question: str, n: int = 3) -> list[arxiv_client.Paper]:
    found = {p.paper_id: p for q in drafter.plan(question) for p in arxiv_client.search(q, 5)}
    return arxiv_client.download_top(list(found.values()), n)


def build_index(papers: list[arxiv_client.Paper]) -> QdrantClient:
    chunks = [c for p in papers for c in ingest.chunk_paper(p)]
    if not chunks:
        raise ValueError("No text found. Scanned PDFs need OCR, which is not supported.")
    qdrant = QdrantClient(":memory:")
    ingest.index(chunks, ingest.embed([c.text for c in chunks]), qdrant)
    return qdrant
