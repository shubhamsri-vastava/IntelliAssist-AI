import unittest

import pymupdf

from src.conversations import (
    conversation_pdf,
    conversation_text,
    create_conversation,
    delete_conversation,
    rename_conversation,
)


class ConversationTests(unittest.TestCase):
    def test_multiple_conversations_have_independent_messages(self):
        first = create_conversation(messages=[{"role": "user", "content": "First"}])
        second = create_conversation(messages=[{"role": "user", "content": "Second"}])
        self.assertNotEqual(first["id"], second["id"])
        self.assertNotEqual(first["messages"], second["messages"])

    def test_rename_and_delete_conversation(self):
        conversation = create_conversation("First")
        rename_conversation(conversation, "Renamed")
        items = {conversation["id"]: conversation}
        deleted = delete_conversation(items, conversation["id"])
        self.assertEqual(deleted["title"], "Renamed")
        self.assertEqual(items, {})

    def test_txt_and_pdf_exports_redact_api_key_patterns(self):
        key = "AIza" + "A" * 35
        conversation = create_conversation("Export", [{"role": "user", "content": f"key {key}"}])
        self.assertNotIn(key, conversation_text(conversation))
        pdf = pymupdf.open(stream=conversation_pdf(conversation), filetype="pdf")
        self.assertIn("[REDACTED]", pdf[0].get_text())
        pdf.close()


if __name__ == "__main__":
    unittest.main()
