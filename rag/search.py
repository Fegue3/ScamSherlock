"""Pesquisa sobre os chunks (a parte «R» do RAG): TF-IDF (scikit-learn) com similaridade do cosseno.

Tokenização para português: minúsculas, SEM acentos (as SMS escrevem «alfandegarias», os
alertas «alfandegárias»), palavras com ≥2 letras e sem palavras funcionais.
Tudo local: o índice é construído em memória a partir de `chunks.jsonl`.

Uso:
    python3 -m rag.search "encomenda retida taxa alfandegária"
"""

from __future__ import annotations

import re
import sys
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from core.io_utils import read_jsonl
from rag.sources import ADVICE

TOKEN = re.compile(r"[a-z0-9]{2,}")
PORTUGUESE_STOPWORDS = frozenset("""
a ao aos aquela aquelas aquele aqueles aquilo as ate com como da das de dela delas dele deles depois
do dos e ela elas ele eles em entre era eram essa essas esse esses esta estas este estes eu foi foram
ha isso isto ja la lhe lhes mais mas me mesmo meu minha muito na nas nem no nos nossa nosso num numa
o os ou para pela pelas pelo pelos por qual quando que quem se sem ser seu seus si sua suas so tambem
te tem ter teu tu tua um uma umas uns voce vos sao esta estao pode podem caso sobre apos ainda
""".split())


def fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(character for character in decomposed if not unicodedata.combining(character))
    return without_marks


def tokenize(text: str) -> list[str]:
    folded = fold_accents(text.casefold())
    tokens = [token for token in TOKEN.findall(folded) if token not in PORTUGUESE_STOPWORDS]
    return tokens


class TfidfRetriever:
    def fit(self, texts: list[str]) -> "TfidfRetriever":
        self._vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        """Similaridade do cosseno entre a pergunta e cada texto (os vetores TF-IDF já vêm normalizados)."""
        query_vector = self._vectorizer.transform([query])
        cosine = (self._matrix @ query_vector.T).toarray().ravel()
        return cosine

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """(índice do texto, pontuação) dos `top_k` melhores com pontuação > 0."""
        query_scores = self.scores(query)
        order = np.argsort(-query_scores, kind="stable")[:top_k]
        results = [(int(index), float(query_scores[index])) for index in order if query_scores[index] > 0]
        return results


def collapse_results(results: list[tuple[int, float]], group_keys: list[str], top_k: int) -> list[tuple[int, float]]:
    """Fica só o melhor resultado de cada grupo (p. ex. documento ou grupo de reformulações)."""
    seen_groups = set()
    collapsed = []
    for index, score in results:
        group = group_keys[index]
        if group in seen_groups:
            continue
        seen_groups.add(group)
        collapsed.append((index, score))
        if len(collapsed) == top_k:
            break
    return collapsed


# --- Pesquisa sobre os chunks do corpus -------------------------------------------------------

class ChunkSearcher:
    """Índice TF-IDF sobre os chunks, construído uma vez e reutilizado em cada SMS."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        texts = [f"{chunk['title']}\n{chunk['text']}" for chunk in chunks]
        self._retriever = TfidfRetriever().fit(texts)
        # Alertas reformulados partilham o grupo; os restantes documentos são o seu próprio grupo.
        self._groups = [chunk["near_duplicate_group"] or chunk["doc_id"] for chunk in chunks]

    @classmethod
    def from_disk(cls) -> "ChunkSearcher":
        return cls(read_jsonl(config.CHUNKS_PATH))

    def retrieve(self, query: str, top_k: int = config.RAG_TOP_K) -> list[tuple[dict, float]]:
        """Os `top_k` chunks mais parecidos com a pergunta, no máximo um por grupo de alertas iguais, e sempre
        pelo menos um conselho geral.

        O corpus é quase todo feito de alertas de fraude: sem o conselho, uma SMS verdadeira só recebia alertas
        de burlas parecidas, e a regra que permite reconhecê-la (p. ex. «todos os links CTT começam por
        www.ctt.pt») nunca chegava ao LLM.
        """
        ranked = collapse_results(self._retriever.search(query, len(self.chunks)), self._groups, len(self.chunks))
        best = ranked[:top_k]
        has_advice = any(self.chunks[index]["kind"] == ADVICE for index, _ in best)
        # Sem palavras em comum com nenhum conselho (p. ex. «Ok, chego às 8»), entra o primeiro, com pontuação 0.
        any_advice = next(((index, 0.0) for index, chunk in enumerate(self.chunks) if chunk["kind"] == ADVICE), None)
        best_advice = next(((index, score) for index, score in ranked if self.chunks[index]["kind"] == ADVICE), any_advice)
        if not has_advice and best_advice is not None:
            best = [*best[:top_k - 1], best_advice]
        results = [(self.chunks[index], score) for index, score in best]
        return results


# --- Linha de comandos ------------------------------------------------------------------------

def main() -> None:
    query = " ".join(sys.argv[1:])
    if not query:
        sys.exit('Uso: python3 -m rag.search "texto a pesquisar"')
    for chunk, score in ChunkSearcher.from_disk().retrieve(query):
        print(f"  {score:.3f}  {chunk['chunk_id']}  {chunk['organization']} · {chunk['title'][:60]}")
        print(f"         {chunk['source_url']}  [{chunk['start_char']}:{chunk['end_char']}]")


if __name__ == "__main__":
    main()
