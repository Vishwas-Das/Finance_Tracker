# Financial Research RAG Challenge — Submission

A RAG service that answers questions about 5 company 10-K filings and
returns grounded, cited answers. Built for the
[rag-challenge-platform](https://rag-challenge-platform.onrender.com/).

## Stack

- **API:** FastAPI + Uvicorn
- **Retrieval:** FAISS, `sentence-transformers/all-MiniLM-L6-v2`
- **PDF parsing:** `pypdf` (pdfplumber available for table-heavy follow-ups)
- **LLM:** Gemini (`gemini-2.5-flash` default)

## Layout

```
1st project/
├── pdfs/                  # 5 annual-report PDFs (source documents)
├── data/index/            # persisted FAISS index (built by ingest.py)
├── src/
│   ├── app.py             # FastAPI: /health, /query, /info
│   ├── rag.py             # retrieval + LLM + citation assembly
│   └── ingest.py          # PDF → chunks → FAISS index
├── requirements.txt
├── Dockerfile
├── .env.example
└── README.md
```

## 1. Setup (local)

```bash
cd "v:/Program Files/Projects/Skill_Labs/1st project"

python -m venv venv
venv/Scripts/activate       # Windows bash; PowerShell: venv\Scripts\Activate.ps1

pip install -r requirements.txt

cp .env.example .env
# edit .env and set GEMINI_API_KEY=...
```

## 2. Build the index (one-off)

```bash
python src/ingest.py
```

This reads every PDF in `pdfs/`, chunks them, embeds with MiniLM, and writes
`data/index/`. Expect ~1–2 minutes on CPU the first time (the embedding
model downloads on first run).

## 3. Run locally

```bash
uvicorn src.app:app --reload --port 8000
```

Smoke-test it:

```bash
curl -s http://localhost:8000/health

curl -s -X POST http://localhost:8000/query \
  -H "content-type: application/json" \
  -d '{"question": "What was Apple total revenue in FY2022?"}'
```

## 4. Dockerized

```bash
docker build -t fin-rag .
docker run --rm -p 8000:8000 --env-file .env fin-rag
```

The image bakes in the embedding model weights and the pre-built FAISS
index, so the container boots in seconds and the first request stays under
the 10s latency budget.

## 5. Deploy (Render)

1. Push this folder to a GitHub repo.
2. On Render → New → Web Service → point it at the repo.
3. Environment = Docker. Add `GEMINI_API_KEY` as an env var.
4. Once live, note the base URL (e.g. `https://fin-rag-xxxx.onrender.com`).
5. Go to `https://rag-challenge-platform.onrender.com/submit`, paste:
   - Team name
   - Base URL (no trailing slash — the harness appends `/health` and `/query`)

## Endpoints

### `GET /health`

```json
{"status": "ok", "model": "gemini-2.5-flash", "version": "1.0.0"}
```

### `POST /query`

Request:

```json
{"question": "What was Apple total revenue in FY2022?", "top_k": 6}
```

Response:

```json
{
  "answer": "Apple reported total net sales of $394,328M for FY2022 [1]...",
  "citations": [
    {
      "company": "Apple Inc.",
      "document": "APPLE_2022_10K.pdf",
      "page": 32,
      "section": "Item 7. Management's Discussion",
      "excerpt": "Total net sales … $394,328 …"
    }
  ],
  "confidence": 0.83,
  "latency_ms": 1420
}
```

## Design notes

- **Company filtering before ranking.** When a question names a company
  explicitly, `rag.py` filters FAISS hits by `metadata.company` and merges
  per-company results. This is what the challenge guide flagged as the
  fix for cross-company comparisons getting dominated by one company.
- **Section metadata.** Chunks are tagged with the nearest preceding
  `Item N.` heading so citations can name a real 10-K section.
- **Arithmetic prompting.** The system prompt explicitly tells the model
  to show its working with numbers from the context — stops it inventing
  figures for YoY/margin questions.
- **Warm cache at boot.** `lifespan` in `app.py` eagerly loads the FAISS
  index + embedder + Gemini client so the first request is fast.

## Scope note

The challenge platform's guide listed 5 PDFs including Tesla, but Tesla's
10-K is **not evaluated** by the scoring harness, and the file is not
available in the official financebench source repo. This submission
indexes the 4 PDFs that are actually in scope:

- APPLE_2022_10K.pdf
- MICROSOFT_2023_10K.pdf
- AMAZON_2022_10K.pdf
- NETFLIX_2022_10K.pdf
