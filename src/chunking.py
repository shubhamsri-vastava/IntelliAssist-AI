
import re


def create_chunks(
    extracted_data,
    chunk_size=900,
    overlap=120
):
    """
    Create paragraph- and sentence-aware chunks.

    Each chunk retains its source filename and page number.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    chunks = []

    for item in extracted_data:

        text = item["text"].strip()

        if not text:
            continue

        # Split text into paragraphs first
        paragraphs = re.split(
            r"\n\s*\n",
            text
        )

        current_chunk = ""

        def save_chunk(content):
            if content.strip():
                chunks.append({
                    "chunk_id": len(chunks) + 1,
                    "file_name": item["file_name"],
                    "page_number": item["page_number"],
                    "text": content.strip()
                })

        for paragraph in paragraphs:

            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Split very long paragraphs into sentences
            if len(paragraph) > chunk_size:

                sentences = re.split(
                    r"(?<=[.!?])\s+",
                    paragraph
                )

            else:
                sentences = [paragraph]

            for sentence in sentences:

                sentence = sentence.strip()

                if not sentence:
                    continue

                candidate = (
                    current_chunk + " " + sentence
                ).strip()

                if len(candidate) <= chunk_size:

                    current_chunk = candidate

                else:

                    if current_chunk:
                        save_chunk(current_chunk)

                    # Preserve some previous context
                    current_chunk = (
                        current_chunk[-overlap:]
                        if len(current_chunk) > overlap
                        else current_chunk
                    )

                    current_chunk = (
                        current_chunk + " " + sentence
                    ).strip()

                    # Handle a single exceptionally long sentence
                    while len(current_chunk) > chunk_size:

                        save_chunk(
                            current_chunk[:chunk_size]
                        )

                        current_chunk = (
                            current_chunk[
                                chunk_size - overlap:
                            ]
                        )

        if current_chunk:
            save_chunk(current_chunk)

    return chunks
