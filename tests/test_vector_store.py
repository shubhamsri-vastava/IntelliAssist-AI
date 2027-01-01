import unittest
import os
from unittest.mock import patch

import numpy as np

from src import vector_store


class VectorStoreTests(unittest.TestCase):
    @patch("src.vector_store.generate_embeddings", return_value=np.array([[0.1] * 384]))
    @patch("src.vector_store._get_collection")
    def test_reindex_upserts_and_removes_stale_chunk_ids(self, get_collection, _embeddings):
        collection = get_collection.return_value
        collection.get.return_value = {"ids": ["doc_1", "doc_2"]}
        chunks = [{"document_id": "doc", "chunk_id": 1, "file_name": "a.txt", "page_number": None, "text": "text"}]
        self.assertEqual(vector_store.store_chunks(chunks), 1)
        collection.upsert.assert_called_once()
        collection.delete.assert_called_once_with(ids=["doc_2"])

    @patch("src.vector_store._get_collection")
    def test_delete_is_scoped_to_one_document(self, get_collection):
        vector_store.delete_document("doc-id")
        get_collection.return_value.delete.assert_called_once_with(where={"document_id": "doc-id"})

    @patch("src.vector_store._get_collection")
    def test_search_scopes_and_filters_by_cosine_distance(self, get_collection):
        collection = get_collection.return_value
        collection.count.return_value = 2
        collection.query.return_value = {
            "ids": [["near", "far"]],
            "documents": [["matched passage", "weak passage"]],
            "metadatas": [[{"document_id": "current"}, {"document_id": "current"}]],
            "distances": [[0.2, 0.8]],
        }
        with patch("src.vector_store.generate_embeddings", return_value=np.array([[0.1] * 384])):
            results = vector_store.search_chunks("question", document_ids=["current"], max_distance=0.65)
        collection.count.assert_called_once_with()
        self.assertEqual(results["ids"], [["near"]])
        self.assertEqual(results["documents"], [["matched passage"]])

    @patch("src.vector_store.generate_embeddings", return_value=np.array([[0.1] * 384]))
    @patch("src.vector_store._get_collection")
    def test_default_cutoff_keeps_relevant_passage_at_point_seventy(self, get_collection, _embeddings):
        collection = get_collection.return_value
        collection.count.return_value = 1
        collection.query.return_value = {
            "ids": [["near"]],
            "documents": [["exact phrase from the synthetic passage"]],
            "metadatas": [[{"document_id": "current"}]],
            "distances": [[0.70]],
        }
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RAG_MAX_COSINE_DISTANCE", None)
            results = vector_store.search_chunks("exact phrase", document_ids=["current"])
        self.assertEqual(results["ids"], [["near"]])
        self.assertEqual(results["distances"], [[0.70]])

    @patch("src.vector_store.generate_embeddings", return_value=np.array([[0.1] * 384]))
    @patch("src.vector_store._get_collection")
    def test_exact_phrase_survives_cutoff_but_unrelated_passage_does_not(self, get_collection, _embeddings):
        collection = get_collection.return_value
        collection.count.return_value = 2
        collection.query.return_value = {
            "ids": [["exact", "unrelated"]],
            "documents": [[
                "A campus library expanded its digital research collections.",
                "A different passage about unrelated events.",
            ]],
            "metadatas": [[{"document_id": "current"}, {"document_id": "current"}]],
            "distances": [[0.91, 0.80]],
        }
        results = vector_store.search_chunks(
            "campus library expanded its digital research collections",
            document_ids=["current"],
            max_distance=0.75,
        )
        self.assertEqual(results["ids"], [["exact"]])
        self.assertEqual(results["distances"], [[0.91]])

    def test_empty_document_filter_returns_no_results(self):
        self.assertEqual(vector_store.search_chunks("question", document_ids=[])["documents"], [[]])


if __name__ == "__main__":
    unittest.main()
