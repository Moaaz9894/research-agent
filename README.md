# Research Agent with Citation Verification

Ask a research question about uploaded PDFs or arXiv papers. Each claim in the answer is linked to a page in a paper and checked by a separate verifier agent.

LLMs can produce citations that look right but are not supported by the source. This project checks them.

## How it works

```
PDF upload / arXiv search -> chunk -> embed -> Qdrant -> retrieve
  -> draft claims -> verify -> revise (max 2 rounds) -> report
```

Two agents:

- **Drafter**: writes claims with chunk ids and rewrites the ones that fail.
- **Verifier**: sees one claim and only its cited chunks, and must quote evidence. Code then checks that the quote really is in the text.

## Stack

Azure OpenAI (`gpt-4.1-mini`, `text-embedding-3-small`), LangGraph, Qdrant, PyMuPDF, Chainlit, pytest.

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # add your endpoint and key
```

Set `AZURE_OPENAI_CHAT_DEPLOYMENT` to your chat deployment name.

## Run

```powershell
chainlit run ui/app.py
```

Attach PDFs with your question, or ask without a file to search arXiv. New uploads replace the previous papers.

From the command line:

```powershell
python -m src.arxiv_client "LLM citation hallucination" --download 3
python -m src.ingest
python -m src.graph "How are unsupported citations detected?"
```

## Tests

```powershell
python -m pytest
```

## Limitations

- The verifier is an LLM and can be wrong. A real quote does not guarantee that it proves the claim.
- No OCR; tables, equations and two-column layouts may extract badly.
- Bibliography and checklist filtering is heuristic.
- arXiv is the only search source.
- Not yet evaluated: a comparison with and without the verifier is planned.
