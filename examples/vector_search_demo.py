
"""Manual vector demo using a temporary Chroma folder, never the app database."""

import os
import tempfile

_demo_database = tempfile.TemporaryDirectory(prefix="intelliassist-vector-demo-")
os.environ["CHROMA_DB_PATH"] = _demo_database.name

from src.vector_store import store_chunks, search_chunks


sample_chunks = [
    {
        "chunk_id": 1,
        "file_name": "sample.pdf",
        "page_number": 1,
        "text": "Artificial intelligence helps computers perform tasks that normally require human intelligence."
    },
    {
        "chunk_id": 2,
        "file_name": "sample.pdf",
        "page_number": 2,
        "text": "Machine learning allows computers to learn patterns from data and improve their predictions."
    },
    {
        "chunk_id": 3,
        "file_name": "sample.pdf",
        "page_number": 3,
        "text": "Cooking requires ingredients such as vegetables, spices and oil."
    }
]


# Store chunks
stored = store_chunks(sample_chunks)

print("Chunks stored:", stored)


# Search the database
query = "How can computers learn from information?"

results = search_chunks(query, top_k=2)

print("\nSearch query:", query)

for i, text in enumerate(results["documents"][0]):

    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print("\nResult:", i + 1)
    print("Text:", text)
    print("Source:", metadata["file_name"])
    print("Page:", metadata["page_number"])
    print("Distance:", distance)
