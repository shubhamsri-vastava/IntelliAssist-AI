import json
from unittest.mock import patch

import pymupdf

from src.chunking import create_chunks
from src.document_loader import extract_text
from src.estimated_ranking import build_catalog, render_ranking
from src.query_retrieval import classify_question, retrieve_keywords, retrieve_structure
from src import rag_pipeline, vector_store


def synthetic_pdf():
    with pymupdf.open() as pdf:
        for text in (
            "Course outline\nUnit I: Measurement\nUnits and simple conversions.",
            "Unit II: Motion\nGraphs and velocity calculations.\n"
            "Unit III: Fields\nVector equations and multi-step problems.",
            "Evaluation and disclaimer\nAssessment rules and grading policy.",
            "Topic | Hours\nOptics | 8\nThermal energy | 6",
        ):
            page = pdf.new_page()
            page.insert_text((72, 72), text)
        return pdf.tobytes()


def scoped_rows(ids=None):
    pages = extract_text("course.pdf", synthetic_pdf())
    chunks = create_chunks(pages)
    rows = [(c["text"], {"document_id": "course", "file_name": "course.pdf",
                         "page_number": c["page_number"], "chunk_id": c["chunk_id"]})
            for c in chunks]
    rows.append(("Unit IV: Unrelated\nOther course material.",
                 {"document_id": "other", "file_name": "other.pdf",
                  "page_number": 1, "chunk_id": 1}))
    return iter((text, meta) for text, meta in rows
                if ids is None or meta["document_id"] in ids)


def test_pdf_chapter_coverage_and_scope():
    with patch("src.query_retrieval.iter_scoped_chunks", side_effect=scoped_rows):
        result = retrieve_structure("Give me the chapters in difficulty order", ["course"])
    assert [m["page_number"] for m in result["metadatas"][0]] == [1, 2]
    text = " ".join(result["documents"][0])
    assert all(title in text for title in ("Measurement", "Motion", "Fields"))
    assert "disclaimer" not in text and "Unrelated" not in text


def test_table_and_page_retrieval():
    with patch("src.query_retrieval.iter_scoped_chunks", side_effect=scoped_rows):
        table = retrieve_keywords("How many hours for thermal energy?", ["course"])
        page = retrieve_keywords("What is on page 4?", ["course"])
    assert "Thermal energy" in table["documents"][0][0]
    assert [m["page_number"] for m in page["metadatas"][0]] == [4]


def test_question_types():
    for question, expected in (
        ("What is the grading policy?", "factual"),
        ("List the chapters", "list"),
        ("Compare units I and II", "comparison"),
        ("Rank chapters by difficulty", "ranking"),
        ("Analyse the syllabus", "analysis"),
        ("Summarise the syllabus", "summary"),
        ("Make a study plan for the chapters", "study_plan"),
    ):
        assert classify_question(question).kind == expected


def ranking_sources():
    return [{"source_number": 1, "file_name": "course.pdf", "document_id": "course",
             "page_number": 1, "excerpt": "Unit I: Measurement\nSimple conversions."},
            {"source_number": 2, "file_name": "course.pdf", "document_id": "course",
             "page_number": 2, "excerpt": "Unit II: Fields\nVector equations."}]


def valid_ranking():
    return {"mode": "estimate", "items": [
        {"id": 1,
         "reason": "Basic conversions require fewer steps."},
        {"id": 2,
         "reason": "Vector equations require more mathematical work."}]}


def test_estimate_is_labelled_and_cited():
    sources = ranking_sources()
    result = render_ranking(json.dumps(valid_ranking()), sources, build_catalog(sources))
    assert "AI-generated estimate" in result["answer"]
    assert "[Source 1]" in result["answer"] and "[Source 2]" in result["answer"]
    assert [s["page_number"] for s in result["sources"]] == [1, 2]


def test_titles_are_taken_from_source_not_model_transcription():
    data = valid_ranking()
    data["items"][0]["title"] = "Invented subject"
    sources = ranking_sources()
    result = render_ranking(json.dumps(data), sources, build_catalog(sources))
    assert "**Unit I: Measurement**" in result["answer"]
    assert "**Unit II: Fields**" in result["answer"]


def test_model_cannot_add_source_labels_in_reasons():
    data = valid_ranking()
    data["items"][0]["reason"] += " [Source 99] [Source 2, Source 3] [Source 1, 4]"
    sources = ranking_sources()
    result = render_ranking(json.dumps(data), sources, build_catalog(sources))
    assert "[Source 99]" not in result["answer"]
    assert "[Source 2, Source 3]" not in result["answer"]
    assert "[Source 1, 4]" not in result["answer"]


def test_rejects_invented_or_incomplete_rankings():
    for mutation in ("duplicate", "unknown", "missing", "official"):
        data = valid_ranking()
        if mutation == "duplicate":
            data["items"][0]["id"] = 2
        elif mutation == "unknown":
            data["items"][0]["id"] = 99
        elif mutation == "missing":
            data["items"].pop()
        else:
            data["mode"] = "official"
            data["evidence"] = "The course has several units."
            data["source"] = 1
        sources = ranking_sources()
        result = render_ranking(json.dumps(data), sources, build_catalog(sources))
        assert not result["sources"] and "could not verify" in result["answer"]
    sources = ranking_sources()
    assert not render_ranking('{"mode":"insufficient"}', sources, build_catalog(sources))["sources"]


def test_ranking_pipeline_uses_structure_and_validates_response():
    class FakeModel:
        def invoke(self, prompt):
            assert "conceptual complexity" in prompt and "JSON" in prompt
            return type("Response", (), {"content": json.dumps(valid_ranking())})()

    rows = [(s["excerpt"], {"document_id": "course", "file_name": s["file_name"],
                            "page_number": s["page_number"], "chunk_id": i})
            for i, s in enumerate(ranking_sources(), 1)]
    with patch("src.query_retrieval.iter_scoped_chunks", return_value=iter(rows)), \
         patch("src.rag_pipeline.get_llm", return_value=FakeModel()), \
         patch("src.rag_pipeline.search_chunks") as semantic:
        result = rag_pipeline.generate_answer("Give me the chapters in difficulty order",
                                              document_ids=["course"])
    semantic.assert_not_called()
    assert "AI-generated estimate" in result["answer"]
    assert len(result["sources"]) == 2


def test_scoped_scan_passes_filter_and_handles_empty_scope():
    with patch("src.vector_store._get_collection") as get:
        get.return_value.get.return_value = {
            "ids": ["a"], "documents": ["text"], "metadatas": [{"document_id": "a"}]}
        assert list(vector_store.iter_scoped_chunks([])) == []
        get.assert_not_called()
        assert list(vector_store.iter_scoped_chunks(["a"], batch_size=5))
        assert get.return_value.get.call_args.kwargs["where"] == {"document_id": {"$in": ["a"]}}
