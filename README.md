# IntelliAssist AI

IntelliAssist AI is a Streamlit document assistant for extracting, indexing, searching, summarising, and analysing PDF, TXT, and DOCX documents. It combines local sentence embeddings and ChromaDB retrieval with Gemini for grounded answers and document analysis.

## Problem

Long documents are time-consuming to search manually. IntelliAssist AI turns uploaded documents into searchable passages, answers questions using relevant passages, and provides passage-level source references.

## Features

- Upload and extract text from PDF, TXT, and DOCX (including DOCX table rows).
- Preprocess and split text into overlapping chunks with filename and page metadata.
- Generate `all-MiniLM-L6-v2` embeddings and store them in local ChromaDB.
- Search and answer questions using document-scoped retrieval and a configurable cosine-distance cutoff.
- Display retrieved passages and source metadata with answers.
- Summarise all extracted document text in bounded overlapping windows.
- Classify sentiment and intent from up to six evenly spaced document excerpts.
- Manage multiple conversations during one Streamlit session and export them as TXT or PDF.
- Remove a document and its ChromaDB records.

## Technology

Python 3.13 · Streamlit · PyMuPDF · python-docx · Sentence Transformers · ChromaDB · LangChain Google GenAI · Gemini · python-dotenv

## Quick start

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GOOGLE_API_KEY` to your own Google AI Studio key. Never commit `.env`. `GEMINI_MODEL` and `RAG_MAX_COSINE_DISTANCE` are optional overrides.

Run the app from the repository root:

```powershell
streamlit run app.py
```

The first indexing operation downloads the embedding model if it is not already cached. You need network access for that download and for Gemini requests.

Run automated tests and syntax checks:

```powershell
python -m pytest -q
Get-ChildItem app.py,src\*.py,tests\*.py | ForEach-Object { python -m py_compile $_.FullName }
git diff --check
```

`pytest.ini` limits test discovery to `tests/`. Manual scripts under `examples/` can download the embedding model or write sample records; they are not part of the automated suite.

## Screenshots

Add current screenshots of Overview, Documents, AI Assistant, AI Summarisation, and Document Insights here before publishing a portfolio copy. Use a safe sample document and ensure screenshots contain no API keys or private document content.

## Architecture and deployment

See [ARCHITECTURE.md](ARCHITECTURE.md), [DEPLOYMENT.md](DEPLOYMENT.md), and [DEMO_CHECKLIST.md](DEMO_CHECKLIST.md).

### Public demo

The Streamlit Community Cloud demo is available at [intelliassist-ai-c6xpue7x4hmzslynvnbl37.streamlit.app](https://intelliassist-ai-c6xpue7x4hmzslynvnbl37.streamlit.app/). Add `GOOGLE_API_KEY` in the app's **Manage app → Settings → Secrets** panel before using Gemini-powered chat, summarisation, or document insights. Do not add the key to GitHub or this repository. Community Cloud's local filesystem is ephemeral, so uploaded documents, local ChromaDB records, and session conversations should be treated as temporary demo data.

## Known limitations

- There is no user authentication or authorization. The app is not safe as a multi-user private document service.
- ChromaDB and its records are stored locally in `chroma_db/` without encryption. Conversation state is session-only and is lost when the Streamlit session ends; exports are downloaded by the user and are not stored by the app.
- Scanned PDFs need OCR, which is not included. DOCX paragraphs and table cells are extracted; headers, footers, images, and layout are not preserved.
- RAG and summary/analysis generation depend on Gemini access, account quotas, and model availability. The cosine-distance threshold is a tunable heuristic, not an accuracy guarantee.
- Long-document sentiment and intent results summarize a bounded sample of up to six excerpts and can miss positions between samples.
- The Community Cloud demo has no external database, background job queue, or durable storage configuration. ChromaDB data can disappear when the app restarts or is rebuilt.

## Future scope

Authentication and per-user storage, OCR, hybrid keyword/vector retrieval, retrieval evaluation, durable conversation storage, asynchronous processing, and deployment monitoring.
