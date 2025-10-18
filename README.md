# MythRAG – Comparative Mythology Generator

An end-to-end, local-friendly RAG app to ask comparative mythology questions and see sources across cultures.

## Features
- Local vector store (no external services required)
- Optional OpenAI synthesis if `OPENAI_API_KEY` is set
- FastAPI backend with a simple web UI
- Sample cross-cultural flood myth corpus

## Quickstart (Windows PowerShell)

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Ingest the sample corpus to build the index:

```powershell
python scripts/ingest.py --corpus data/corpus/myths.jsonl --out data/index --dim 768
```

4. Run the server:

```powershell
uvicorn app.main:app --reload --port 8000
```

5. Open the UI: http://localhost:8000

Type a question like: "How do flood myths compare across cultures?"

## Optional: OpenAI for Synthesis
Create a `.env` file in project root:

```
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
```

Without the key, the app returns a concise extractive summary with sources.

## Project Structure
- `app/` – FastAPI app
  - `core/` – retriever and RAG pipeline
  - `routes/` – API routes
- `public/` – static UI (index.html, app.js, styles.css)
- `data/` – corpus and built index
- `scripts/` – ingestion
- `tests/` – unit tests

## Testing

```powershell
pytest -q
```

## Notes
- The local embedding uses hashed character 3-grams. It’s simple, deterministic, and works well for demo-scale retrieval.
- For a larger dataset, consider switching to a real embedding model and a vector DB. The code isolates retriever logic to make that easy.
