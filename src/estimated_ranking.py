"""Build source-backed ranking IDs and validate model ordering."""
import json
import re

from src.query_retrieval import _HEADING


def is_difficulty_ranking(question, question_type):
    return question_type.structure and question_type.kind == "ranking" and bool(
        re.search(r"\b(difficulty|difficult|easiest|hardest|easier|harder|easy|hard)\b",
                  question, re.I)
    )


RANKING_FORMAT = """
Rank the numbered entries in the RANKING CATALOG from easiest to hardest.
Use each catalog ID exactly once. Do not transcribe or invent titles.
Explain each placement using the source descriptions, considering conceptual
complexity, prerequisites, mathematics and problem solving. Reasons are your
analysis, not official syllabus facts. Return ONLY JSON, without markdown:
{"mode":"estimate","items":[{"id":1,"reason":"brief explanation"}]}
If there is insufficient evidence to compare the entries, return
{"mode":"insufficient","items":[]}.
Use mode "official" only if the document explicitly gives a difficulty order.
For official mode also include "source" (source number) and "evidence" (an
exact quote of the explicit order). A syllabus sequence is not a difficulty order.
"""


def _normal(text):
    return " ".join(text.casefold().split())


def _source_title(tail):
    """Take the first source line after the heading; never use model titles."""
    lines = tail.lstrip(" \t\r\n:.-–—").splitlines()
    if not lines:
        return ""
    title = re.split(r"(?<=[.!?])\s", lines[0].strip(), maxsplit=1)[0]
    if len(title) > 160:
        title = title[:161].rsplit(" ", 1)[0] + "…"
    return title


def build_catalog(sources, question=""):
    entries = []
    matches = []
    for source in sources:
        headings = list(_HEADING.finditer(source["excerpt"]))
        for i, match in enumerate(headings):
            end = headings[i + 1].start() if i + 1 < len(headings) else len(source["excerpt"])
            title = _source_title(source["excerpt"][match.end():end])
            if title:
                matches.append((source, match, title))
    requested = {w.rstrip("s") for w in re.findall(
        r"\b(chapters?|units?|modules?|sections?|topics?)\b", question.casefold())}
    primary = {"chapter", "unit", "module"}
    kinds = (requested | primary if requested & primary else requested)
    if not kinds:
        kinds = primary if any(m.group(1).casefold() in primary for _, m, _ in matches) else set()
    seen = set()
    for source, match, title in matches:
        if kinds and match.group(1).casefold() not in kinds:
            continue
        key = (source.get("document_id", source["file_name"]), _normal(match.group(0)))
        if key in seen:
            continue
        seen.add(key)
        entries.append({"id": len(entries) + 1, "label": match.group(0),
                        "title": title, "source": source["source_number"]})
    return entries


def render_ranking(raw, sources, catalog):
    """Only render IDs and titles derived from retrieved source passages."""
    fallback = {
        "answer": "I could not verify enough chapter titles and descriptions to rank them. "
                  "Please provide the relevant syllabus pages or more detail.",
        "sources": [],
    }
    try:
        raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", raw, flags=re.I)
        data = json.loads(raw)
        if data.get("mode") not in {"estimate", "official"} or len(catalog) < 2:
            return fallback
        by_id = {entry["id"]: entry for entry in catalog}
        items = data["items"]
        if not isinstance(items, list) or len(items) != len(catalog):
            return fallback
        lines, used, seen = [], set(), set()
        for item in items:
            identifier, reason = item["id"], item["reason"]
            if type(identifier) is not int or identifier in seen or not isinstance(reason, str) or not reason.strip():
                return fallback
            # The application adds the verified citation; model reasons must
            # not introduce extra source labels.
            reason = re.sub(
                r"\[\s*Source\s+\d+(?:\s*[,;]\s*(?:Source\s+)?\d+)*\s*\]",
                "", reason, flags=re.I,
            ).strip()
            if not reason:
                return fallback
            entry = by_id[identifier]
            seen.add(identifier)
            used.add(entry["source"])
            title = entry["title"].rstrip(" :–—-")
            lines.append(f"{len(lines) + 1}. **{entry['label']}: {title}**"
                         f" — {reason} [Source {entry['source']}]")
        if data["mode"] == "official":
            evidence, number = data.get("evidence", ""), data.get("source")
            by_number = {s["source_number"]: s for s in sources}
            if (number not in by_number or not isinstance(evidence, str)
                    or not re.search(r"difficult|easiest|hardest", evidence, re.I)
                    or _normal(evidence) not in _normal(by_number[number]["excerpt"])):
                return fallback
            positions = [_normal(evidence).find(_normal(by_id[item["id"]]["label"]))
                         for item in items]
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
