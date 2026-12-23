"""Search arXiv and download PDFs.

CLI:  python -m src.arxiv_client "retrieval augmented generation hallucination" --download 3
"""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import arxiv
from pydantic import BaseModel

DATA_DIR = Path("data")


class Paper(BaseModel):
    paper_id: str          # e.g. "2401.01234v2"
    title: str
    authors: list[str]
    abstract: str
    published: str         # YYYY-MM-DD
    pdf_url: str
    pdf_path: str | None = None


def search(query: str, max_results: int = 10, data_dir: Path = DATA_DIR) -> list[Paper]:
    """Search by relevance. Falls back to the cached result if arXiv is unreachable."""
    key = hashlib.sha1(f"{query}|{max_results}".encode()).hexdigest()[:12]
    cache = data_dir / "searches" / f"{key}.json"
    try:
        client = arxiv.Client(page_size=max_results, delay_seconds=3.0, num_retries=3)
        request = arxiv.Search(query=query, max_results=max_results,
                               sort_by=arxiv.SortCriterion.Relevance)
        papers = [
            Paper(
                paper_id=r.get_short_id(),
                title=" ".join(r.title.split()),
                authors=[a.name for a in r.authors],
                abstract=" ".join(r.summary.split()),
                published=r.published.date().isoformat(),
                pdf_url=r.pdf_url,
            )
            for r in client.results(request)
            if r.pdf_url
        ]
    except Exception as exc:
        if cache.exists():
            print(f"arXiv failed ({exc}); using cached results.")
            return [Paper(**p) for p in json.loads(cache.read_text(encoding="utf-8"))]
        raise RuntimeError(f"arXiv search failed and nothing is cached: {exc}") from exc

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps([p.model_dump() for p in papers], indent=2), encoding="utf-8")
    return papers


def download(paper: Paper, data_dir: Path = DATA_DIR) -> Paper:
    """Download one PDF (skipped if already on disk) and return the paper with pdf_path set."""
    path = data_dir / "pdfs" / f"{paper.paper_id.replace('/', '_')}.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(paper.pdf_url,
                                         headers={"User-Agent": "research-agent/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
        if not content.startswith(b"%PDF"):
            raise ValueError(f"{paper.pdf_url} did not return a PDF")
        path.write_bytes(content)
        time.sleep(3)  # be polite to arXiv
    return paper.model_copy(update={"pdf_path": str(path)})


def download_top(papers: list[Paper], n: int, data_dir: Path = DATA_DIR) -> list[Paper]:
    """Download the first n PDFs that succeed, then write the manifest ingest.py reads."""
    done: list[Paper] = []
    for paper in papers:
        if len(done) == n:
            break
        try:
            done.append(download(paper, data_dir))
        except Exception as exc:
            print(f"Skipping {paper.paper_id}: {exc}")
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "papers.json").write_text(
        json.dumps([p.model_dump() for p in done], indent=2), encoding="utf-8")
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--download", type=int, default=0, help="number of PDFs to download")
    args = parser.parse_args()

    papers = search(args.query, args.max_results)
    for i, p in enumerate(papers, 1):
        print(f"{i:2}. [{p.paper_id}] {p.published}  {p.title}".encode("ascii", "replace").decode())
    if args.download:
        done = download_top(papers, args.download)
        print(f"\nDownloaded {len(done)} PDFs; manifest in {DATA_DIR / 'papers.json'}")


if __name__ == "__main__":
    main()
