import unittest
from unittest.mock import patch

from src import rag_pipeline


class FakeLLM:
    def __init__(self, response):
        self.response = response

    def invoke(self, prompt):
        return type("Response", (), {"content": self.response})()


class RagPipelineTests(unittest.TestCase):
    @patch("src.rag_pipeline.search_chunks")
    @patch("src.rag_pipeline.get_llm")
    def test_only_retrieved_source_labels_survive(self, get_llm, search):
        search.return_value = {
            "documents": [["A source passage."]],
            "metadatas": [[{"file_name": "notes.txt", "page_number": 2}]],
            "distances": [[0.2]],
        }
        get_llm.return_value = FakeLLM("Supported claim [Source 1]. Unsupported [Source 9].")
        result = rag_pipeline.generate_answer("What is stated?", document_ids=["doc"])
        self.assertIn("[Source 1]", result["answer"])
        self.assertNotIn("[Source 9]", result["answer"])
        self.assertEqual(result["sources"][0]["file_name"], "notes.txt")
        search.assert_called_once_with("What is stated?", top_k=4, document_ids=["doc"])

    @patch("src.rag_pipeline.search_chunks")
    @patch("src.rag_pipeline.get_llm")
    def test_abstention_does_not_show_irrelevant_source_cards(self, get_llm, search):
        search.return_value = {
            "documents": [["An unrelated retrieved passage."]],
            "metadatas": [[{"file_name": "notes.txt", "page_number": 1}]],
            "distances": [[0.6]],
        }
        get_llm.return_value = FakeLLM(
            "I could not find any information about that in the document."
        )

        result = rag_pipeline.generate_answer("What was served?", document_ids=["doc"])

        self.assertIn("could not find", result["answer"])
        self.assertEqual(result["sources"], [])

    @patch("src.rag_pipeline.search_chunks", return_value={"documents": [[]]})
    @patch("src.rag_pipeline.get_llm")
    def test_no_evidence_skips_generation(self, get_llm, _search):
        result = rag_pipeline.generate_answer("Unanswerable question", document_ids=["doc"])
        self.assertEqual(result["sources"], [])
        get_llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
