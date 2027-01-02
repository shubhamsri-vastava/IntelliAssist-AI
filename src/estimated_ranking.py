"""Validate chapter ranking responses against the retrieved source text."""
import json
import re

from src.query_retrieval import _HEADING


def is_difficulty_ranking(question, question_type):
    return question_type.structure and question_type.kind == "ranking" and bool(
        re.search(r"\b(difficulty|difficult|easiest|hardest|easier|harder|easy|hard)\b",
                  question, re.I)
    )


RANKING_FORMAT = """
Return ONLY a JSON object, with no markdown. Use this schema:
{"mode":"estimate","items":[{"label":"exact heading label, e.g. Unit I",
"title":"exact title copied immediately after the label",
"source":1,"reason":"brief explanation of difficulty"}],"missing":""}
Order items from easiest to hardest. Include every relevant labelled chapter,
unit or module supported by the context, once. Copy the label and title
verbatim from the indicated source; do not invent titles. Use the descriptions
to compare conceptual complexity, prerequisites, maths and problem solving.
The reasons are your analysis, not syllabus facts. If evidence is insufficient
to identify and compare chapters, return {"mode":"insufficient","items":[],
"missing":"briefly say what information is needed"}.
Use mode "official" only if the document explicitly gives a difficulty order;
include "evidence" containing an exact quote of that order from its "source"
(an integer at the top level). A syllabus sequence alone is not a difficulty order.
"""


def _normal(text):
    return " ".join(text.casefold().split())


def render_ranking(raw, sources):
    """Return an answer and only source cards whose heading/title were verified."""
    fallback = {
        "answer": "I could not verify enough chapter titles and descriptions to rank them. "
                  "Please provide the relevant syllabus pages or more detail.",
        "sources": [],
    }
    try:
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I)
        data = json.loads(raw)
        if data.get("mode") == "insufficient":
            return fallback
        if data.get("mode") not in {"estimate", "official"}:
            return fallback
        by_number = {s["source_number"]: s for s in sources}
        items = data["items"]
        if not isinstance(items, list) or len(items) < 2:
            return fallback
        lines, used, seen = [], set(), set()
        expected = set()
        for source in sources:
            for match in _HEADING.finditer(source["excerpt"]):
                if match.group(1).casefold() in {"chapter", "unit", "module"}:
                    expected.add((source.get("document_id", source["file_name"]),
                                  _normal(match.group(0))))
        for item in items:
            number = item["source"]
            source = by_number[number]
            label, title, reason = item["label"], item["title"], item["reason"]
            if not all(isinstance(v, str) and v.strip() for v in (label, title, reason)):
                return fallback
            excerpt = source["excerpt"]
            matches = list(_HEADING.finditer(excerpt))
            found = False
            for index, match in enumerate(matches):
                if _normal(match.group(0)) != _normal(label):
                    continue
                end = matches[index + 1].start() if index + 1 < len(matches) else len(excerpt)
                tail = excerpt[match.end():end].lstrip(" \t\r\n:.-–—")
                if _normal(tail).startswith(_normal(title)):
                    found = True
                    break
            key = (source.get("document_id", source["file_name"]), _normal(label))
            if not found or key in seen:
                return fallback
            seen.add(key)
            used.add(number)
            lines.append(f"{len(lines) + 1}. **{label}: {title}** — {reason} [Source {number}]")
        if not expected <= seen:
            return fallback
        if data["mode"] == "official":
            evidence = data.get("evidence", "")
            number = data.get("source")
            if (number not in by_number or not isinstance(evidence, str)
                    or len(evidence.strip()) < 12
                    or not re.search(r"difficult|easiest|hardest", evidence, re.I)
                    or _normal(evidence) not in _normal(by_number[number]["excerpt"])):
                return fallback
            positions = [_normal(evidence).find(label) for _, label in [
                (None, _normal(item["label"])) for item in items
            ]]
            if any(p < 0 for p in positions) or positions != sorted(positions):
                return fallback
            used.add(number)
            heading = f"**Official difficulty order** [Source {number}]"
        else:
            heading = "**AI-generated estimate: easiest to hardest**\n\nThis is not an official syllabus ranking."
        return {"answer": heading + "\n\n" + "\n".join(lines),
                "sources": [s for s in sources if s["source_number"] in used]}
    except (KeyError, TypeError, ValueError, AttributeError):
        return fallback
