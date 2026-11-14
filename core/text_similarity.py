"""Comparar textos: forma canónica (cópias exatas) e semelhança de Jaccard entre documentos.

Jaccard = |A ∩ B| / |A ∪ B| sobre os conjuntos de palavras. Calcula-se para todos os pares de
uma vez com uma matriz esparsa binária (A·Aᵀ dá as interseções).
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

WORD_PATTERN = r"(?u)\b\w+\b"
WHITESPACE = re.compile(r"\s+")


def comparison_key(text: str) -> str:
    """Forma canónica para cópias exatas: NFC, minúsculas, espaços únicos."""
    normalized = unicodedata.normalize("NFC", text).casefold()
    single_spaced = WHITESPACE.sub(" ", normalized)
    return single_spaced.strip()


def jaccard_matrix(texts: list[str]) -> np.ndarray:
    """Matriz n×n de semelhança de Jaccard entre os conjuntos de palavras dos textos."""
    vectorizer = CountVectorizer(binary=True, lowercase=True, token_pattern=WORD_PATTERN)
    matrix = vectorizer.fit_transform(texts)
    intersections = (matrix @ matrix.T).toarray().astype(float)
    set_sizes = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    unions = set_sizes[:, None] + set_sizes[None, :] - intersections
    with np.errstate(divide="ignore", invalid="ignore"):
        similarities = np.where(unions > 0, intersections / unions, 0.0)
    return similarities
