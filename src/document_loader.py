
import pymupdf
from docx import Document
from io import BytesIO
from pathlib import Path


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


def extract_text(file_name, file_bytes):
    """
    Extract text from PDF, TXT, or DOCX files.

    Returns a list of dictionaries containing
    extracted text and source information.
    """

    if not isinstance(file_bytes, (bytes, bytearray)):
        raise ValueError("The uploaded file data is invalid.")
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Files must be 25 MB or smaller.")

    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Supported file formats are PDF, TXT and DOCX.")
    extracted_data = []

    # PDF extraction
    if extension == ".pdf":
        with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf_document:
            if len(pdf_document) > 2000:
                raise ValueError("PDF files must contain 2,000 pages or fewer.")
            for page_number, page in enumerate(pdf_document, start=1):
                text = page.get_text().strip()
                if text:
                    extracted_data.append({
                        "file_name": file_name,
                        "page_number": page_number,
                        "text": text
                    })

    # TXT extraction
    elif extension == ".txt":
        text = file_bytes.decode("utf-8-sig").strip()

        if text:
            extracted_data.append({
                "file_name": file_name,
                "page_number": None,
                "text": text
            })

    # DOCX extraction
    elif extension == ".docx":
        document = Document(BytesIO(file_bytes))

        paragraphs = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        table_rows = [
            " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            for table in document.tables
            for row in table.rows
        ]
        text = "\n".join(paragraphs + [row for row in table_rows if row])

        if text:
            extracted_data.append({
                "file_name": file_name,
                "page_number": None,
                "text": text
            })

    else:
        raise ValueError("Unsupported file format.")

    if not extracted_data:
        raise ValueError(
            "No readable text found in this document. "
            "The file may be empty or scanned."
        )

    return extracted_data
