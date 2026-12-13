"""Small, dependency-light helpers shared across the project."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from textSummarizer.logging import logger


class ConfigBox(dict):
    """A dict whose keys are also reachable as attributes.

    ``cfg["model_name"]`` and ``cfg.model_name`` are equivalent, which keeps the
    configuration layer readable. Nested dicts are wrapped lazily on access.
    """

    def __getattr__(self, item: str) -> Any:
        try:
            value = self[item]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(item) from exc
        if isinstance(value, dict) and not isinstance(value, ConfigBox):
            value = ConfigBox(value)
            self[item] = value
        return value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def read_yaml(path: Path | str) -> ConfigBox:
    """Load a YAML file and return it with attribute-style access."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        content = yaml.safe_load(handle)

    if content is None:
        raise ValueError(f"YAML file is empty: {path}")

    logger.info("Loaded YAML file: %s", path)
    return ConfigBox(content)


def create_directories(paths: Iterable[Path | str], verbose: bool = True) -> None:
    """Create every directory in ``paths``, ignoring ones that already exist."""
    for raw_path in paths:
        path = Path(raw_path)
        path.mkdir(parents=True, exist_ok=True)
        if verbose:
            logger.info("Created directory: %s", path)


def save_json(path: Path | str, data: dict) -> None:
    """Write ``data`` to ``path`` as indented JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4, ensure_ascii=False)
    logger.info("Saved JSON file: %s", path)


def load_json(path: Path | str) -> ConfigBox:
    """Read a JSON file into a :class:`ConfigBox`."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return ConfigBox(json.load(handle))


def get_size(path: Path | str) -> str:
    """Return an approximate human-readable file size."""
    size_in_kb = round(Path(path).stat().st_size / 1024)
    return f"~ {size_in_kb} KB"


_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
# A newline with no blank line either side: a soft wrap inside a paragraph.
_SOFT_WRAP_RE = re.compile(r"(?<!\n)\n(?!\n)")


def clean_text(text: str) -> str:
    """Normalise raw text extracted from files or pasted by a user.

    Repairs words split across lines by a hyphen (common in PDFs), turns soft
    line wraps into spaces, collapses runs of spaces, and trims excess blank
    lines while preserving paragraph breaks.

    PDF and hard-wrapped text extraction ends every visual line with a
    newline. Those are presentation, not structure: left in, they make
    sentence splitting and the final summary read as broken lines.
    """
    if not text:
        return ""

    text = text.replace(" ", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = _SOFT_WRAP_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    text = "\n\n".join(block.strip() for block in text.split("\n\n"))
    return text.strip()


def word_count(text: str) -> int:
    """Count whitespace-delimited words."""
    return len(text.split()) if text else 0


def reading_time_minutes(text: str, words_per_minute: int = 200) -> float:
    """Estimate reading time in minutes, rounded to one decimal place."""
    return round(word_count(text) / max(words_per_minute, 1), 1)


__all__ = [
    "ConfigBox",
    "read_yaml",
    "create_directories",
    "save_json",
    "load_json",
    "get_size",
    "clean_text",
    "word_count",
    "reading_time_minutes",
]
