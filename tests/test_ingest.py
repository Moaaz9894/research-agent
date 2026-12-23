import pymupdf
from qdrant_client import QdrantClient

from src.arxiv_client import Paper
from src.ingest import COLLECTION, chunk_paper, index, split_text


def make_paper(tmp_path):
    doc = pymupdf.open()
    for text in ["Intro. " + "Models can hallucinate citations. " * 20,
                 "Method. " + "We check every claim. " * 20 + "\nReferences\n[1] Someone."]:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 800), text)
    path = tmp_path / "p.pdf"
    doc.save(path)
    return Paper(paper_id="1234.5678v1", title="T", authors=["A"], abstract="a",
                 published="2026-01-01", pdf_url="x", pdf_path=str(path))


def test_split_respects_size_and_covers_text():
    text = " ".join(f"w{i}" for i in range(1000))
    pieces = split_text(text, size=300, overlap=50)
    assert all(len(p) <= 300 for p in pieces)
    assert set(text.split()) <= set(" ".join(pieces).split())


def test_chunks_have_unique_ids_and_no_references(tmp_path):
    chunks = chunk_paper(make_paper(tmp_path))
    assert len({c.chunk_id for c in chunks}) == len(chunks) > 0
    assert {c.page for c in chunks} == {1, 2}
    assert not any("Someone" in c.text for c in chunks)


def test_index_rebuilds_collection(tmp_path):
    chunks = chunk_paper(make_paper(tmp_path))
    qdrant = QdrantClient(":memory:")
    for _ in range(2):
        index(chunks, [[1.0, 0.0]] * len(chunks), qdrant)
    assert qdrant.count(COLLECTION).count == len(chunks)
