# Capstone demonstration checklist

## Prepare

- Use a non-sensitive sample PDF or DOCX with a few clear facts, a recommendation, and a question or feedback passage.
- Confirm `.env` contains a working `GOOGLE_API_KEY` and is not staged in Git.
- Start from a clean browser session and run `streamlit run app.py`.

## Demonstration flow (5–10 minutes)

1. Show the Overview dashboard and explain the upload → chunk → embedding → retrieval flow.
2. Upload a PDF, TXT, or DOCX; process it and show extracted page/section counts.
3. Index the documents and run a semantic search using a paraphrase of a fact in the file.
4. Ask a grounded question in AI Assistant; open the source passage card and confirm its document/page.
5. Ask a question whose answer is absent and show the insufficient-evidence response.
6. Generate a full-document summary and download the TXT result.
7. Open Document Insights, run sentiment/intent analysis, and show the sampled excerpt plus its rationale.
8. Create a second conversation, rename it, switch between it and the first, then export TXT/PDF.
9. Remove the sample document and explain that its vector records are deleted.

## Representative questions

- “What are the report's main findings?”
- “Which date is the submission deadline?”
- “What does the author recommend doing next?”
- “Does the document mention a budget?” (use when absent to demonstrate evidence limits)

## Evaluation evidence

- Run `python -m pytest -q` and record the exact result.
- Show source cards and the matching excerpt, not only the generated answer.
- Explain that semantic similarity uses a configurable heuristic distance cutoff.
- Explain that analysis samples up to six excerpts and that confidence scores are intentionally omitted.

## Known talking points

- Key engineering challenges: extraction across formats, chunk metadata, document-scoped retrieval, stale-record cleanup, structured Gemini response handling, and local persistence boundaries.
- Current limitations: no authentication or encryption, no OCR, no durable conversations, and no multi-user isolation.
