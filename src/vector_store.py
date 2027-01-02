
import os
from functools import lru_cache

import chromadb

from src.embeddings import generate_embeddings


CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")


@lru_cache(maxsize=1)
def _get_collection():
    """Open local Chroma storage only when indexing, searching, or deleting."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    return client.get_or_create_collection(
        name="intelliassist_documents_v2",
        metadata={"hnsw:space": "cosine"},
    )


def store_chunks(chunks):
    """
    Generate embeddings and store chunks in ChromaDB.
    """

    if not chunks:
        raise ValueError("No chunks available.")

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    ids = []
    metadatas = []
    document_ids = set()

    for chunk in chunks:

        document_id = chunk.get(
            "document_id",
            chunk["file_name"]
        )
        document_ids.add(document_id)

        ids.append(
            f"{document_id}_{chunk['chunk_id']}"
        )

        metadatas.append({
            "document_id": document_id,
            "file_name": chunk["file_name"],
            "page_number": (
                chunk["page_number"]
                if chunk["page_number"] is not None
                else 0
            ),
            "chunk_id": chunk["chunk_id"]
        })

    collection = _get_collection()
    collection.upsert(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadatas
    )

    # Remove outdated chunks when a document is re-indexed with fewer chunks.
    for document_id in document_ids:
        existing = collection.get(
            where={"document_id": document_id},
            include=["metadatas"],
        )
        stale_ids = set(existing.get("ids", [])) - set(ids)
        if stale_ids:
            collection.delete(ids=list(stale_ids))

    return len(chunks)


def delete_document(document_id):
    """Delete all vector records belonging to one document."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("A valid document ID is required.")
    _get_collection().delete(where={"document_id": document_id})


def iter_scoped_chunks(document_ids=None, batch_size=500, limit=20000):
    """Read indexed text and provenance in bounded batches, respecting scope."""
    if document_ids is not None:
        document_ids = list(document_ids)
        if not document_ids:
            return
    options = ({"where": {"document_id": {"$in": document_ids}}}
               if document_ids is not None else {})
    collection = _get_collection()
    offset = 0
    while offset < limit:
        size = min(batch_size, limit - offset)
        batch = collection.get(limit=size, offset=offset,
                               include=["documents", "metadatas"], **options)
        ids = batch.get("ids", [])
        for text, metadata in zip(batch.get("documents") or [], batch.get("metadatas") or []):
            if text and metadata:
                yield text, metadata
        if len(ids) < size:
            break
        offset += len(ids)


def search_chunks(query, top_k=3, document_ids=None, max_distance=None):
    """
    Retrieve the most relevant document chunks.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")
    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if max_distance is None:
        try:
            max_distance = float(os.getenv("RAG_MAX_COSINE_DISTANCE", "0.75"))
        except ValueError as error:
            raise ValueError("RAG_MAX_COSINE_DISTANCE must be a number between 0 and 2.") from error
    if not isinstance(max_distance, (int, float)) or not 0 <= max_distance <= 2:
        raise ValueError("RAG_MAX_COSINE_DISTANCE must be between 0 and 2.")

    query_options = {}
    if document_ids is not None:
        document_ids = list(document_ids)
        if not document_ids:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        query_options["where"] = {"document_id": {"$in": document_ids}}

    collection = _get_collection()
    # Chroma's count() does not accept the same `where` filter as query().
    # Count the collection to cap n_results, then let query apply document scope.
    total_records = collection.count()
    if total_records == 0:
        return {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

    query_embedding = generate_embeddings([query])

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, total_records),
        **query_options,
    )

    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]
    normalized_query = " ".join(query.casefold().split())
    keep = [
        i
        for i, distance in enumerate(distances)
        if distance is not None
        and (
            distance <= max_distance
            or (
                i < len(documents)
                and normalized_query in " ".join(documents[i].casefold().split())
            )
        )
    ]
    for key in ("ids", "documents", "metadatas", "distances", "embeddings"):
        rows = results.get(key)
        if rows and rows[0] is not None:
            results[key] = [[rows[0][i] for i in keep if i < len(rows[0])]]

    return results
