"""Extract text from the downloaded PDFs, chunk, embed and index in Qdrant.

CLI:  python -m src.ingest --dry-run   # extract + chunk only, no Azure calls
      python -m src.ingest             # also embed and index
"""
import argparse
import json
import os
import re
import unicodedata
import uuid
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from src.arxiv_client import DATA_DIR, Paper

COLLECTION = "papers"
CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
REFERENCES = re.compile(r"^\s*(\d+\.?\s*)?(references|bibliography)\s*$",
                        re.IGNORECASE | re.MULTILINE)


class Chunk(BaseModel):
    chunk_id: str          # "<paper_id>:p<page>:c<index>"
    paper_id: str
    title: str
    page: int
    text: str


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)      # expands ligatures such as "fi"
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n([a-z])", r"\1\2", text)  # join hyphenated line breaks
    return " ".join(text.split())


def extract_pages(pdf_path: str) -> list[str]:
    """Raw text per page, cut at the References heading (second half of the paper only)."""
    with pymupdf.open(pdf_path) as doc:
        pages = [page.get_text() for page in doc]
    for i in range(len(pages) // 2, len(pages)):
        match = REFERENCES.search(pages[i])
        if match:
            return pages[:i] + [pages[i][:match.start()]]
    return pages


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Overlapping chunks that break on spaces."""
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def looks_like_references(text: str) -> bool:
    """True for chunks that are mostly bibliography entries."""
    markers = r"arXiv preprint|arXiv:\d|Proceedings of|\bpages \d+|doi:|URL https?://"
    return len(re.findall(markers, text)) >= 3


def chunk_paper(paper: Paper) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, raw in enumerate(extract_pages(paper.pdf_path), 1):
        if page_no > 5 and "NeurIPS Paper Checklist" in raw:
            break                     # submission boilerplate, not evidence
        for piece in split_text(clean(raw)):
            if len(piece) < 100 or looks_like_references(piece):
                continue
            chunks.append(Chunk(
                chunk_id=f"{paper.paper_id}:p{page_no}:c{len(chunks)}",
                paper_id=paper.paper_id, title=paper.title, page=page_no, text=piece))
    return chunks


def embed(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    load_dotenv()
    client = OpenAI(
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/openai/v1/",
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        max_retries=5,
    )
    model = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-small")
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        response = client.embeddings.create(model=model, input=texts[i:i + batch_size])
        vectors.extend(item.embedding for item in response.data)
    return vectors


def index(chunks: list[Chunk], vectors: list[list[float]], qdrant: QdrantClient) -> None:
    """Rebuild the collection, so papers from an earlier question don't leak into this one."""
    if qdrant.collection_exists(COLLECTION):
        qdrant.delete_collection(COLLECTION)
    qdrant.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
    qdrant.upsert(COLLECTION, points=[
        models.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, c.chunk_id)),
                           vector=v, payload=c.model_dump())
        for c, v in zip(chunks, vectors, strict=True)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest = DATA_DIR / "papers.json"
    if not manifest.exists():
        raise SystemExit("No data/papers.json. Run src.arxiv_client with --download first.")

    chunks: list[Chunk] = []
    for item in json.loads(manifest.read_text(encoding="utf-8")):
        paper = Paper(**item)
        found = chunk_paper(paper)
        print(f"{paper.paper_id}: {len(found)} chunks")
        chunks.extend(found)
    if not chunks:
        raise SystemExit("No text extracted.")

    (DATA_DIR / "chunks.jsonl").write_text(
        "\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    if args.dry_run:
        print(f"Dry run: {len(chunks)} chunks written to data/chunks.jsonl")
        return

    vectors = embed([c.text for c in chunks])
    qdrant = QdrantClient(path=str(DATA_DIR / "qdrant"))
    try:
        index(chunks, vectors, qdrant)
    finally:
        qdrant.close()
    print(f"Indexed {len(chunks)} chunks into data/qdrant")


if __name__ == "__main__":
    main()
