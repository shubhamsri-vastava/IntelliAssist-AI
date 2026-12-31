"""Session-scoped conversation helpers and safe TXT/PDF exports."""

import re
import textwrap
import uuid
from datetime import datetime, timezone

import pymupdf


SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
)


def create_conversation(title="New conversation", messages=None, document_ids=None):
    return {
        "id": uuid.uuid4().hex,
        "title": title.strip()[:80] or "New conversation",
        "messages": list(messages or []),
        "document_ids": list(document_ids or []),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def rename_conversation(conversation, title):
    title = title.strip()[:80]
    if not title:
        raise ValueError("Conversation title cannot be empty.")
    conversation["title"] = title


def delete_conversation(conversations, conversation_id):
    """Remove one conversation and return its record."""
    if conversation_id not in conversations:
        raise KeyError("Conversation not found.")
    return conversations.pop(conversation_id)


def redact_secrets(text):
    for pattern in SECRET_PATTERNS:
        text = pattern.sub("[REDACTED]", text)
    return text


def conversation_text(conversation):
    lines = [f"IntelliAssist AI conversation: {conversation['title']}", ""]
    for message in conversation.get("messages", []):
        role = "You" if message.get("role") == "user" else "IntelliAssist AI"
        lines.append(f"{role}: {redact_secrets(str(message.get('content', '')))}")
        sources = message.get("sources", [])
        if sources:
            source_names = ", ".join(
                f"{source.get('file_name', 'Document')} (page {source.get('page_number', 'N/A')})"
                for source in sources
            )
            lines.append(f"Sources: {redact_secrets(source_names)}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def conversation_pdf(conversation):
    """Build a simple readable PDF export without writing chat data to disk."""
    document = pymupdf.open()
    page = document.new_page()
    y = 54
    for paragraph in conversation_text(conversation).splitlines() or [""]:
        wrapped = textwrap.wrap(paragraph, width=96) or [""]
        for line in wrapped:
            if y > page.rect.height - 48:
                page = document.new_page()
                y = 54
            page.insert_text((54, y), line, fontsize=10, fontname="helv")
            y += 15
    output = document.tobytes()
    document.close()
    return output
