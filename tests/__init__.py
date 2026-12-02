"""Peças partilhadas pelos testes."""

import hashlib
import math
import re

WORD = re.compile(r"\w{3,}")
KEYWORD_DIMENSIONS = 64


class KeywordEmbedder:
    """Um embedder falso e rápido para os testes: cada palavra soma 1 numa dimensão. Uma dimensão fixa evita o vetor
    nulo (textos sem palavras em comum ficam a uma distância igual)."""

    name = "keywords"

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = [self._vector(text) for text in texts]
        return vectors

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * KEYWORD_DIMENSIONS
        vector[0] = 1.0
        for word in WORD.findall(text.casefold()):
            vector[1 + int(hashlib.md5(word.encode()).hexdigest(), 16) % (KEYWORD_DIMENSIONS - 1)] += 1.0
        length = math.sqrt(sum(value * value for value in vector))
        normalized = [value / length for value in vector]
        return normalized
