"""Question routing and scoped retrieval for document structure questions."""
import math
import re
from collections import Counter
from dataclasses import dataclass

from src.vector_store import iter_scoped_chunks


@dataclass(frozen=True)
class QuestionType:
    kind: str
    structure: bool


def classify_question(question):
    """Classify the requested operation; the structure flag is independent."""
    q = question.casefold()
    structure = bool(re.search(
        r"\b(chapters?|units?|modules?|syllabus|curriculum|topics?|headings?|"
        r"sections?|table of contents|course outline|tables?|pages?)\b", q
    ))
    patterns = (
        ("ranking", r"\b(rank|ranking|order|easiest|hardest|difficulty|difficult|easier|harder)\b"),
        ("study_plan", r"\b(study plan|study schedule|recommend|revision plan|prepare for)\b"),
        ("comparison", r"\b(compare|comparison|difference|differences|versus|vs)\b"),
        ("summary", r"\b(summarize|summarise|summary|overview)\b"),
        ("list", r"\b(list|names|name the|which chapters|what chapters|what units|table of contents)\b"),
        ("analysis", r"\b(analyse|analyze|analysis|explain why|evaluate)\b"),
    )
    for kind, pattern in patterns:
        if re.search(pattern, q):
            return QuestionType(kind, structure)
    # A plural structural question often asks for a list even without 'list'.
    if structure and re.search(r"\b(chapters|units|modules|topics|sections|headings)\b", q):
        return QuestionType("list", True)
    return QuestionType("factual", structure)


# Explicit labels are more reliable than semantic similarity for a syllabus.
# Keep the label and its identifier so repeated overlap does not dominate.
_HEADING = re.compile(
    r"\b(chapter|unit|module|section|topic)\s+([0-9]+(?:\.[0-9]+)*|[IVXLCDM]+)"
    r"(?=\s*[:.\-–—]|\s+[A-Z][a-z])", re.IGNORECASE
)


def _headings(text):
    return {(m.group(1).casefold(), m.group(2).casefold()) for m in _HEADING.finditer(text)}


def retrieve_structure(question, document_ids=None, max_chunks=48):
    """Collect distinct labelled sections across the scoped documents.

    A chapter ranking needs coverage, not just the nearest few vectors. Scan
    indexed text in batches and keep passages that introduce a heading.
    """
    requested = set(re.findall(
        r"\b(chapters?|units?|modules?|sections?|topics?)\b", question.casefold()
    ))
    requested = {word.rstrip("s") for word in requested}
    target = re.search(
        r"\b(chapter|unit|module|section|topic)\s+([0-9]+(?:\.[0-9]+)*|[IVXLCDM]+)\b",
        question, re.IGNORECASE,
    )
    page = re.search(r"\bpage\s+(\d+)\b", question, re.IGNORECASE)
    candidates = []
    for text, meta in iter_scoped_chunks(document_ids):
        if page and meta.get("page_number") != int(page.group(1)):
            continue
        labels = _headings(text)
        if not labels:
            continue
        # Units and modules commonly serve as chapter labels in course outlines.
        preferred = {label for label in labels if label[0] in requested}
        if requested & {"chapter", "unit", "module"}:
            preferred |= {label for label in labels if label[0] in {"chapter", "unit", "module"}}
        if not requested and re.search(r"\b(syllabus|curriculum|course outline|table of contents)\b", question, re.I):
            preferred = {label for label in labels if label[0] in {"chapter", "unit", "module"}}
            preferred = preferred or labels
        if not preferred and requested:
            continue
        if target and (target.group(1).casefold(), target.group(2).casefold()) not in labels:
            continue
        candidates.append((text, meta, preferred or labels))
    def richness(item):
        text = item[0]
        matches = list(_HEADING.finditer(text))
        descriptions = []
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            tail = text[match.end():end]
            # A contents entry with dot leaders is weaker than a description.
            descriptions.append(min(len(re.sub(r"\s+", " ", tail).strip()), 300)
                                - 200 * bool(re.search(r"\.{3,}", tail)))
        return max(descriptions, default=0)

    # Prefer descriptions over repeated contents entries for the same label.
    candidates.sort(key=richness, reverse=True)
    chosen = []
    seen = set()
    for text, meta, labels in candidates:
        doc = meta.get("document_id", meta.get("file_name", ""))
        keys = {(doc, *label) for label in labels}
        if not keys <= seen:
            seen.update(keys)
            chosen.append((text, meta, labels))
    chosen.sort(key=lambda item: (
        str(item[1].get("document_id", item[1].get("file_name", ""))),
        item[1].get("page_number", 0) or 0, item[1].get("chunk_id", 0),
    ))
    selected = [(text, meta) for text, meta, _ in chosen[:max_chunks]]
    return {
        "documents": [[text for text, _ in selected]],
        "metadatas": [[meta for _, meta in selected]],
        "distances": [[None] * len(selected)],
        "truncated": len(chosen) > max_chunks,
    }


_STOP = set("""a an the and or of to in on for from with is are was were be been
what which who how why can could would should give me tell show please about
document documents chapter chapters unit units module modules section sections
topic topics syllabus curriculum heading headings table tables page pages
list names name order rank ranking difficulty easiest hardest""".split())


def _terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.casefold())
            if len(word) > 2 and word not in _STOP]


def retrieve_keywords(question, document_ids=None, max_chunks=8):
    """Rank scoped passages by lexical evidence when headings are unavailable."""
    terms = set(_terms(question))
    page = re.search(r"\bpage\s+(\d+)\b", question, re.IGNORECASE)
    if not terms and not page:
        return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    candidates = []
    frequencies = Counter()
    for text, meta in iter_scoped_chunks(document_ids):
        if page and meta.get("page_number") != int(page.group(1)):
            continue
        counts = Counter(_terms(text))
        matches = terms & counts.keys()
        if matches or page:
            frequencies.update(matches)
            candidates.append((text, meta, counts, matches))
    n = len(candidates)
    def score(item):
        _, _, counts, matches = item
        return sum(math.log(1 + (n + 1) / (frequencies[t] + 1))
                   * counts[t] / (counts[t] + 1.2) for t in matches) / (
                       1 + sum(counts.values()) / 150)
    candidates.sort(key=score, reverse=True)
    selected = candidates[:max_chunks]
    return {"documents": [[x[0] for x in selected]],
            "metadatas": [[x[1] for x in selected]],
            "distances": [[None] * len(selected)]}
