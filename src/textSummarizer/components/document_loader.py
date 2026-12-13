"""Extract plain text from uploaded documents.

Supported formats and the library behind each::

    .txt / .md  ->  built-in, with encoding detection
    .pdf        ->  pypdf   (per-page text extraction)
    .docx       ->  python-docx (paragraphs + table cells)

Parsers are imported lazily so a missing optional dependency only breaks the
one format that needs it, not the whole app.
"""

from __future__ import annotations

import io
from pathlib import Path

from textSummarizer.constants import SUPPORTED_EXTENSIONS
from textSummarizer.logging import logger
from textSummarizer.utils.common import clean_text, word_count


class DocumentError(ValueError):
    """Raised when a document cannot be read or contains no usable text."""


class ExtractedDocument:
    """The text pulled out of one file, plus a little provenance."""

    def __init__(self, text: str, filename: str, file_type: str, pages: int = 0):
        self.text = text
        self.filename = filename
        self.file_type = file_type
        self.pages = pages

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "file_type": self.file_type,
            "pages": self.pages,
            "word_count": word_count(self.text),
            "characters": len(self.text),
        }


# ----------------------------------------------------------------------
# Per-format readers
# ----------------------------------------------------------------------
def _read_txt(data: bytes) -> str:
    """Decode a text file, trying the most likely encodings in turn."""
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _read_pdf(data: bytes) -> tuple[str, int]:
    """Extract text from every page of a PDF."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError(
            "Reading PDFs requires pypdf. Install it with: pip install pypdf"
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"This PDF could not be opened: {exc}") from exc

    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")  # many PDFs are encrypted with an empty password
        except Exception as exc:
            raise DocumentError(
                "This PDF is password protected. Remove the password and retry."
            ) from exc

    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            pages.append(page.extract_text() or "")
        except Exception as exc:  # one broken page should not kill the upload
            logger.warning("Could not read page %d: %s", number, exc)

    return "\n\n".join(pages), len(reader.pages)


def _read_docx(data: bytes) -> str:
    """Extract paragraphs and table cells from a Word document."""
    try:
        import docx
    except ImportError as exc:
        raise DocumentError(
            "Reading .docx requires python-docx. "
            "Install it with: pip install python-docx"
        ) from exc

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"This Word document could not be opened: {exc}") from exc

    parts = [p.text for p in document.paragraphs if p.text and p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))

    return "\n\n".join(parts)


# ----------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------
def extract_text(data: bytes, filename: str) -> ExtractedDocument:
    """Dispatch ``data`` to the reader matching ``filename``'s extension."""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentError(
            f"Unsupported file type '{extension or 'unknown'}'. "
            f"Supported formats: {supported}"
        )

    if not data:
        raise DocumentError("The uploaded file is empty.")

    pages = 0
    if extension == ".pdf":
        raw, pages = _read_pdf(data)
    elif extension == ".docx":
        raw = _read_docx(data)
    else:
        raw = _read_txt(data)

    text = clean_text(raw)
    if not text:
        raise DocumentError(
            "No text could be extracted. If this is a scanned document, it "
            "contains images rather than text and needs OCR first."
        )

    logger.info(
        "Extracted %d words from %s (%s)", word_count(text), filename, extension
    )
    return ExtractedDocument(
        text=text, filename=filename, file_type=extension.lstrip("."), pages=pages
    )


def extract_text_from_path(path: Path | str) -> ExtractedDocument:
    """Read a document straight off disk - handy for scripts and tests."""
    path = Path(path)
    if not path.exists():
        raise DocumentError(f"File not found: {path}")
    return extract_text(path.read_bytes(), path.name)


__all__ = [
    "extract_text",
    "extract_text_from_path",
    "ExtractedDocument",
    "DocumentError",
]
