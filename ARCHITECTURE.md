# Architecture

## Components

```mermaid
flowchart TD
    U[User in Streamlit] --> A[app.py: workspace and session state]
    A --> L[src/document_loader.py]
    L --> P[src/text_preprocessing.py]
    P --> C[src/chunking.py]
    C --> E[src/embeddings.py: all-MiniLM-L6-v2]
    E --> V[(ChromaDB: local chroma_db)]
    A --> S[src/vector_store.py: filtered semantic search]
    S --> V
    S --> R[src/rag_pipeline.py]
    R --> G[Gemini via LangChain]
    G --> R
    A --> M[Summary and document analysis]
    M --> G
```

## Ingestion and indexing

1. Streamlit accepts PDF, TXT, or DOCX files up to 25 MB each.
2. `document_loader.py` extracts PDF page text, decoded TXT, and DOCX paragraphs/table rows. Empty or malformed input raises an error.
3. `text_preprocessing.py` normalizes spaces and line breaks.
4. `chunking.py` creates overlapping chunks with source filename and page/section metadata.
5. `embeddings.py` loads `sentence-transformers/all-MiniLM-L6-v2` on first use and normalizes vectors.
6. `vector_store.py` upserts deterministic document/chunk IDs into a persistent Chroma collection and removes stale chunk IDs after successful reindexing.

## Retrieval-Augmented Generation

`search_chunks()` embeds a query, filters Chroma records to the active conversation's document IDs, and applies a cosine-distance threshold (`RAG_MAX_COSINE_DISTANCE`, default `0.75`; lower is closer). A passage is also retained when the normalized query appears literally in the returned passage, so an exact phrase is not lost just because its embedding distance exceeds the cutoff. Unrelated passages still have to pass the cosine threshold. RAG passes matching passages and their source metadata to Gemini. If no passage meets either condition, it returns an insufficient-evidence response without calling Gemini. Source labels in the answer are checked against the retrieved passage labels, and the UI displays those retrieved passages in the citation cards.

The cutoff is a practical filter, not a calibrated relevance score. Tune it against a representative set of queries before making quality claims.

## Summaries and document analysis

Summarisation uses the complete extracted text in overlapping character windows and combines section summaries. Sentiment and intent analysis sends up to six evenly spaced verbatim excerpts (at most 1,800 characters each) in a single Gemini call. It validates returned categories and aggregates the valid excerpt labels. No model confidence is displayed.

## State and privacy boundaries

- Processed documents, analyses, and conversations are held in Streamlit session state.
- ChromaDB is local persistent storage shared by the running app process. Queries are filtered to document IDs known to the current session, but there is no authentication or tenant model.
- Removing a document deletes its Chroma records and current-session metadata. The app does not encrypt local data.
- Conversations are not persisted between sessions. TXT/PDF exports are generated in memory and downloaded; common Google/OpenAI key patterns are redacted from export text.
