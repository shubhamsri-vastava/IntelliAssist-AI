"""Helpers for normalising responses returned by LangChain chat models."""


def extract_text(response):
    """Return readable text from a string, message, or structured content blocks."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") in ("text", "output_text"):
                value = item.get("text", "")
                if isinstance(value, str):
                    parts.append(value)
        return "\n".join(part for part in parts if part).strip()
    return str(content).strip() if content is not None else ""
