"""Tests for document text extraction."""

from __future__ import annotations

import pytest

from textSummarizer.components.document_loader import DocumentError, extract_text


def test_reads_plain_text():
    document = extract_text(b"Hello world. This is a test.", "notes.txt")
    assert "Hello world" in document.text
    assert document.file_type == "txt"


def test_reads_markdown():
    document = extract_text(b"# Title\n\nSome body text here.", "readme.md")
    assert "Some body text" in document.text


def test_decodes_non_utf8_bytes():
    # cp1252 smart quote - must not raise.
    document = extract_text(b"Caf\x92 notes and more text.", "a.txt")
    assert document.text


def test_rejects_unsupported_extension():
    with pytest.raises(DocumentError, match="Unsupported file type"):
        extract_text(b"data", "spreadsheet.xlsx")


def test_rejects_empty_file():
    with pytest.raises(DocumentError, match="empty"):
        extract_text(b"", "empty.txt")


def test_rejects_whitespace_only_file():
    with pytest.raises(DocumentError):
        extract_text(b"   \n\n\t  ", "blank.txt")


def test_rejects_corrupt_pdf():
    with pytest.raises(DocumentError):
        extract_text(b"this is definitely not a pdf", "broken.pdf")


def test_metadata_dict_shape():
    document = extract_text(b"One two three four five.", "x.txt")
    meta = document.to_dict()
    assert meta["word_count"] == 5
    assert meta["filename"] == "x.txt"
