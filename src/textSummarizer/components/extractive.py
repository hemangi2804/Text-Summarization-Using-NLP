"""Extractive summarisation with TextRank.

This engine picks the most central sentences from the original text. It needs
only numpy, loads instantly, and never invents facts - which makes it both a
dependable fallback when transformers are unavailable and the safer choice for
legal or medical text where paraphrasing is risky.

How TextRank works, in one picture::

    sentences -> TF-IDF vectors -> cosine similarity graph -> PageRank -> top N

Each sentence is a node. Two nodes are linked in proportion to how much
vocabulary they share. PageRank then rewards sentences that are similar to many
*other important* sentences, which is a good proxy for "this is the main point".
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from textSummarizer.components.text_processing import split_sentences

#: Common words that carry little topical signal.
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "aren't", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can",
    "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having",
    "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "isn't", "it", "its", "itself", "just",
    "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves",
    "out", "over", "own", "same", "shan't", "she", "should", "shouldn't",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't",
    "we", "were", "weren't", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "won't", "would", "wouldn't", "you",
    "your", "yours", "yourself", "yourselves",
}

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]+")


def _tokenize(sentence: str) -> list[str]:
    """Lowercase word tokens with stopwords and very short words removed."""
    return [
        word
        for word in (match.group(0).lower() for match in _WORD_RE.finditer(sentence))
        if len(word) > 2 and word not in STOPWORDS
    ]


def _build_tfidf_matrix(token_lists: list[list[str]]) -> np.ndarray:
    """Build an L2-normalised TF-IDF matrix of shape (n_sentences, n_terms)."""
    vocabulary: dict[str, int] = {}
    for tokens in token_lists:
        for token in tokens:
            vocabulary.setdefault(token, len(vocabulary))

    n_sentences = len(token_lists)
    n_terms = len(vocabulary)
    if n_terms == 0:
        return np.zeros((n_sentences, 0), dtype=np.float64)

    matrix = np.zeros((n_sentences, n_terms), dtype=np.float64)
    document_frequency = np.zeros(n_terms, dtype=np.float64)

    for row, tokens in enumerate(token_lists):
        counts = Counter(tokens)
        if not counts:
            continue
        highest = max(counts.values())
        for token, count in counts.items():
            column = vocabulary[token]
            # Sub-linear, length-normalised term frequency.
            matrix[row, column] = 0.5 + 0.5 * (count / highest)
            document_frequency[column] += 1.0

    idf = np.log((1.0 + n_sentences) / (1.0 + document_frequency)) + 1.0
    matrix *= idf

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _pagerank(similarity: np.ndarray, damping: float = 0.85,
              iterations: int = 100, tolerance: float = 1.0e-6) -> np.ndarray:
    """Power-iteration PageRank over a dense, symmetric similarity matrix."""
    n = similarity.shape[0]
    if n == 0:
        return np.zeros(0)

    row_sums = similarity.sum(axis=1, keepdims=True)
    # Nodes with no neighbours become uniform teleport targets.
    dangling = (row_sums.ravel() == 0.0)
    row_sums[row_sums == 0.0] = 1.0
    transition = similarity / row_sums
    if dangling.any():
        transition[dangling] = 1.0 / n

    scores = np.full(n, 1.0 / n)
    for _ in range(iterations):
        updated = (1.0 - damping) / n + damping * (transition.T @ scores)
        if np.abs(updated - scores).sum() < tolerance:
            return updated
        scores = updated
    return scores


def _position_prior(index: int, total: int) -> float:
    """Mild bonus for opening sentences, which usually carry the thesis."""
    if total <= 1:
        return 1.0
    return 1.0 + 0.25 * math.exp(-3.0 * index / total)


class ExtractiveSummarizer:
    """Rank sentences by TextRank centrality and return the best ones."""

    name = "extractive"

    def summarize(self, text: str, target_sentences: int = 5) -> str:
        """Return the ``target_sentences`` most central sentences, in order."""
        sentences = split_sentences(text)
        if not sentences:
            return ""
        if len(sentences) <= target_sentences:
            return " ".join(sentences)

        token_lists = [_tokenize(sentence) for sentence in sentences]
        tfidf = _build_tfidf_matrix(token_lists)

        if tfidf.shape[1] == 0:
            selected = sorted(range(target_sentences))
            return " ".join(sentences[i] for i in selected)

        # Rows are L2-normalised, so the dot product is already cosine similarity.
        similarity = tfidf @ tfidf.T
        np.fill_diagonal(similarity, 0.0)
        similarity[similarity < 0.0] = 0.0

        scores = _pagerank(similarity)
        total = len(sentences)
        scores = np.array(
            [score * _position_prior(i, total) for i, score in enumerate(scores)]
        )

        best = np.argsort(scores)[::-1][:target_sentences]
        return " ".join(sentences[i] for i in sorted(best))

    def keywords(self, text: str, top_n: int = 8) -> list[str]:
        """Return the most distinctive terms in ``text``, for UI topic chips."""
        sentences = split_sentences(text) or [text]
        token_lists = [_tokenize(sentence) for sentence in sentences]
        tfidf = _build_tfidf_matrix(token_lists)
        if tfidf.shape[1] == 0:
            return []

        vocabulary: dict[str, int] = {}
        for tokens in token_lists:
            for token in tokens:
                vocabulary.setdefault(token, len(vocabulary))
        index_to_term = {index: term for term, index in vocabulary.items()}

        weights = tfidf.sum(axis=0)
        ranked = np.argsort(weights)[::-1][:top_n]
        return [index_to_term[int(i)] for i in ranked if weights[int(i)] > 0]


__all__ = ["ExtractiveSummarizer", "STOPWORDS"]
