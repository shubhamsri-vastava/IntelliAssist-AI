import unittest
from io import BytesIO

import pymupdf
from docx import Document

from src.chunking import create_chunks
from src.document_loader import extract_text
from src.llm_utils import extract_text as normalise_response
from src.document_analysis import analyse_document, select_excerpts


class CorePipelineTests(unittest.TestCase):
    def test_long_document_sampling_is_bounded_and_spans_document(self):
        text = " ".join(f"section-{i}" for i in range(5000))
        excerpts = select_excerpts(text, max_excerpts=6, excerpt_chars=100)
        self.assertEqual(len(excerpts), 6)
        self.assertIn("section-0", excerpts[0]["text"])
        self.assertIn("section-4999", excerpts[-1]["text"])
        self.assertTrue(all(len(item["text"]) <= 100 for item in excerpts))

    def test_near_threshold_document_uses_distinct_excerpts(self):
        text = ("word " * 360) + "lastword"
        excerpts = select_excerpts(text, excerpt_chars=1800)

        self.assertEqual(len(excerpts), 4)
        self.assertTrue(all(item["text"] for item in excerpts))
        self.assertTrue(all(len(item["text"]) < 600 for item in excerpts))
        self.assertIn("word", excerpts[0]["text"])
        self.assertIn("lastword", excerpts[-1]["text"])

    def test_analysis_validates_and_aggregates_model_labels(self):
        class FakeLLM:
            def invoke(self, prompt):
                return type("Response", (), {"content": '{"results": ['
                    '{"index": 1, "sentiment": "Positive", "intent": "Feedback", "explanation": "Praises the outcome."}, '
                    '{"index": 2, "sentiment": "Neutral", "intent": "Information", "explanation": "States a fact."}, '
                    '{"index": 999, "sentiment": "Negative", "intent": "Complaint"}'
                    ']}'})()

        result = analyse_document("A" * 1800 + " " + "B" * 100, FakeLLM())
        self.assertEqual(result["sentiment"], "Positive")
        self.assertEqual(result["intent"], "Information")
        self.assertEqual(result["analysed_excerpt_count"], 2)
        self.assertEqual(result["sampled_excerpt_count"], 4)
        self.assertTrue(result["excerpts"][0]["excerpt"].startswith("A"))

    def test_normalises_structured_text_blocks(self):
        response = type("Response", (), {
            "content": [
                {"type": "text", "text": "First part."},
                {"type": "image", "url": "ignored"},
                {"type": "text", "text": "Second part."},
            ]
        })()
        self.assertEqual(normalise_response(response), "First part.\nSecond part.")

    def test_pdf_extracts_text_from_every_page(self):
        pdf = pymupdf.open()
        for page_text in ("Page one content", "Page two content"):
            page = pdf.new_page()
            page.insert_text((72, 72), page_text)
        pdf_bytes = pdf.tobytes()
        pdf.close()

        pages = extract_text("two-pages.pdf", pdf_bytes)
        self.assertEqual([page["page_number"] for page in pages], [1, 2])
        self.assertEqual([page["text"] for page in pages], ["Page one content", "Page two content"])

    def test_docx_extracts_table_rows(self):
        document = Document()
        table = document.add_table(rows=1, cols=2)
        table.cell(0, 0).text = "Deadline"
        table.cell(0, 1).text = "May 12"
        payload = BytesIO()
        document.save(payload)
        extracted = extract_text("facts.docx", payload.getvalue())
        self.assertIn("Deadline | May 12", extracted[0]["text"])

    def test_rejects_unsupported_and_oversized_uploads(self):
        with self.assertRaises(ValueError):
            extract_text("script.exe", b"not a document")
        with self.assertRaises(ValueError):
            extract_text("large.txt", b"x" * (25 * 1024 * 1024 + 1))

    def test_chunks_keep_source_metadata_and_content(self):
        chunks = create_chunks([{
            "file_name": "notes.txt",
            "page_number": None,
            "text": "Alpha is the first topic.\n\nBeta is the second topic.",
        }], chunk_size=40, overlap=5)
        joined = " ".join(chunk["text"] for chunk in chunks)
        self.assertIn("Alpha is the first topic.", joined)
        self.assertIn("Beta is the second topic.", joined)
        self.assertTrue(all(chunk["file_name"] == "notes.txt" for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
