"""Shared pytest fixtures."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

# Tests must never download a 1.5 GB model.
os.environ.setdefault("TS_ENGINE", "extractive")


@pytest.fixture(scope="session")
def sample_text() -> str:
    """A multi-paragraph passage long enough to be worth summarising."""
    return (
        "Natural language processing combines linguistics and computer science "
        "to help machines work with human language. Early systems relied on "
        "hand-written grammatical rules. Those rules were brittle and failed "
        "on anything their authors had not anticipated.\n\n"
        "Statistical methods replaced them in the 1990s. Rather than encoding "
        "what language is, researchers showed models large amounts of text and "
        "let them infer the patterns. Probabilistic translation and tagging "
        "models consistently beat the rule-based systems they replaced.\n\n"
        "Neural networks went further. Word embeddings represented meaning as "
        "position in a vector space, placing words used in similar contexts "
        "near one another. The transformer architecture then let every word "
        "attend to every other word directly, removing the distance limits "
        "that recurrent networks suffered from.\n\n"
        "Summarisation tests whether a system has genuinely understood a text. "
        "Extractive methods score existing sentences and return the best ones, "
        "which is factually safe but often reads poorly. Abstractive methods "
        "write new sentences, which reads naturally but can occasionally "
        "assert something the source never said. Many production systems "
        "combine both approaches to get the benefits of each."
    )


@pytest.fixture(scope="session")
def client():
    """A FastAPI test client bound to the real application."""
    from app import app
    from fastapi.testclient import TestClient

    with TestClient(app) as test_client:
        yield test_client
