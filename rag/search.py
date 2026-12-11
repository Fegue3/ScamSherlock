"""Pesquisa sobre os chunks (a parte «R» do RAG): híbrida, TF-IDF + embeddings do bge-m3 numa base vetorial Chroma.

Dois rankings dos mesmos chunks, juntos por Reciprocal Rank Fusion (`config.RETRIEVAL_MODE` escolhe um só, para comparar):
- TF-IDF (palavras em comum): acerta quando a SMS usa os termos exatos do alerta («PIN», «ctt.pt», «alfândega»);
- embeddings (significado): cada chunk e a SMS viram um vetor; encontra o alerta certo mesmo sem palavras em comum.
Tudo local: o modelo corre no llama-cpp e o Chroma guarda os vetores em disco (`config.VECTOR_DB_DIR`). O índice é
construído na 1.ª utilização e reaproveitado enquanto os chunks e o modelo forem os mesmos.

Uso:
    python3 -m rag.search "encomenda retida taxa alfandegária"
    python3 -m rag.search --build        # só constrói a base vetorial (o run.sh faz isto)
"""

from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from pathlib import Path
from typing import Protocol

import chromadb
import numpy as np
from chromadb.api import ClientAPI
from chromadb.config import Settings
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from core.io_utils import read_jsonl
from core.llm_local import ensure_model_file_exists
from rag.sources import ADVICE

# Sem telemetria: o Chroma não pode contactar ninguém (o sistema tem de funcionar sem Internet).
CHROMA_SETTINGS = Settings(anonymized_telemetry=False)
COSINE_SPACE = {"hnsw": {"space": "cosine"}}
BUILD_FLAG = "--build"


# --- TF-IDF ----------------------------------------------------------------------------------
# Tokenização para português: minúsculas, SEM acentos (as SMS escrevem «alfandegarias», os alertas «alfandegárias»),
# palavras com ≥2 letras e sem palavras funcionais.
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
    def __init__(self, texts: list[str]):
        self._vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True)
        self._matrix = self._vectorizer.fit_transform(texts)

    def ranked(self, query: str) -> list[tuple[int, float]]:
        """Os textos com pontuação > 0, do melhor para o pior: (posição, cosseno; os vetores já vêm normalizados)."""
        scores = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")
        ranking = [(int(index), float(scores[index])) for index in order if scores[index] > 0]
        return ranking


def reciprocal_rank_fusion(rankings: list[list[tuple[int, float]]], k: int) -> list[tuple[int, float]]:
    """Junta rankings pela posição, não pela pontuação (cossenos TF-IDF e de embeddings não são comparáveis):
    cada texto soma 1/(k + posição) em cada ranking onde aparece."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for position, (index, _score) in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (k + position)
    ranking = sorted(fused.items(), key=lambda item: -item[1])
    return ranking


# --- Embeddings ------------------------------------------------------------------------------

class TextEmbedder(Protocol):
    """Transforma textos em vetores normalizados (comprimento 1)."""

    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LlamaCppEmbedder:
    """O bge-m3 no llama-cpp, no CPU; o modelo só é carregado no primeiro pedido."""

    def __init__(self, spec: config.LLMModelSpec = config.EMBEDDING_MODEL, name: str = config.EMBEDDING_MODEL_NAME):
        self.name = name
        self._model_path = spec.path
        self._model = None

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().embed(texts, normalize=True)
        return vectors

    def _load(self):
        if self._model is None:
            from llama_cpp import Llama

            ensure_model_file_exists(self._model_path)
            self._model = Llama(
                model_path=str(self._model_path),
                embedding=True,
                n_ctx=config.EMBEDDING_CONTEXT_TOKENS,
                n_batch=config.EMBEDDING_CONTEXT_TOKENS,
                n_ubatch=config.EMBEDDING_CONTEXT_TOKENS,
                n_gpu_layers=config.EMBEDDING_GPU_LAYERS,
                verbose=False,
            )
        return self._model


def chunk_text(chunk: dict) -> str:
    """O que é transformado em vetor: o título do alerta dá o tema, o texto dá os pormenores."""
    text = f"{chunk['title']}\n{chunk['text']}"
    return text


def collection_name(chunks: list[dict], embedder: TextEmbedder) -> str:
    """Muda sempre que os chunks ou o modelo mudam: assim nunca se pesquisa num índice desatualizado."""
    fingerprint = hashlib.sha256(embedder.name.encode())
    for chunk in chunks:
        fingerprint.update(chunk_text(chunk).encode())
    name = f"{config.VECTOR_DB_COLLECTION_PREFIX}-{fingerprint.hexdigest()[:16]}"
    return name


def open_collection(client: ClientAPI, chunks: list[dict], embedder: TextEmbedder):
    """A coleção com os vetores dos chunks; se ainda não existir, cria-a e apaga as versões antigas."""
    name = collection_name(chunks, embedder)
    collection = client.get_or_create_collection(name, configuration=COSINE_SPACE)
    if collection.count() == len(chunks):
        return collection
    for old in client.list_collections():
        if old.name != name and old.name.startswith(config.VECTOR_DB_COLLECTION_PREFIX):
            client.delete_collection(old.name)
    vectors = embedder.embed([chunk_text(chunk) for chunk in chunks])
    # O id é a posição do chunk na lista: a pesquisa devolve-o e chega-se ao chunk sem mais consultas.
    collection.upsert(ids=[str(index) for index in range(len(chunks))], embeddings=vectors)
    return collection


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
    """Pesquisa sobre os chunks: os índices são construídos uma vez e reutilizados em cada SMS."""

    def __init__(self, chunks: list[dict], embedder: TextEmbedder, client: ClientAPI | None = None,
                 mode: str = config.RETRIEVAL_MODE):
        """Sem `client`, a base vetorial fica só em memória (para os testes)."""
        if mode not in config.RETRIEVAL_MODES:
            raise ValueError(f"Modo de pesquisa desconhecido: {mode} (opções: {', '.join(config.RETRIEVAL_MODES)})")
        self.chunks = chunks
        self.mode = mode
        self._embedder = embedder
        self._tfidf = TfidfRetriever([chunk_text(chunk) for chunk in chunks]) if mode != "embeddings" else None
        self._collection = None
        if mode != "tfidf":
            self._collection = open_collection(client or chromadb.EphemeralClient(settings=CHROMA_SETTINGS), chunks,
                                               embedder)
        # Alertas reformulados partilham o grupo; os restantes documentos são o seu próprio grupo.
        self._groups = [chunk["near_duplicate_group"] or chunk["doc_id"] for chunk in chunks]

    @classmethod
    def from_disk(cls, vector_db_dir: Path = config.VECTOR_DB_DIR) -> "ChunkSearcher":
        client = chromadb.PersistentClient(path=str(vector_db_dir), settings=CHROMA_SETTINGS)
        searcher = cls(read_jsonl(config.CHUNKS_PATH), LlamaCppEmbedder(), client)
        return searcher

    def ranked(self, query: str) -> list[tuple[int, float]]:
        """Os chunks do mais parecido com a pergunta para o menos: (posição, pontuação do modo escolhido)."""
        if self.mode == "tfidf":
            return self._tfidf.ranked(query)
        if self.mode == "embeddings":
            return self._embedding_ranked(query)
        ranking = reciprocal_rank_fusion([self._tfidf.ranked(query), self._embedding_ranked(query)],
                                         config.RRF_K)
        return ranking

    def _embedding_ranked(self, query: str) -> list[tuple[int, float]]:
        """Todos os chunks pela similaridade do cosseno entre o seu vetor e o da pergunta."""
        query_vector = self._embedder.embed([query])
        answer = self._collection.query(query_embeddings=query_vector, n_results=len(self.chunks),
                                        include=["distances"])
        ranking = [(int(chunk_id), 1 - distance) for chunk_id, distance in zip(answer["ids"][0], answer["distances"][0])]
        return ranking

    def retrieve(self, query: str, top_k: int = config.RAG_TOP_K) -> list[tuple[dict, float]]:
        """Os `top_k` chunks mais parecidos com a pergunta, no máximo um por grupo de alertas iguais, e sempre
        pelo menos um conselho geral.

        O corpus é quase todo feito de alertas de fraude: sem o conselho, uma SMS verdadeira só recebia alertas
        de burlas parecidas, e a regra que permite reconhecê-la (p. ex. «todos os links CTT começam por
        www.ctt.pt») nunca chegava ao LLM.
        """
        ranked = collapse_results(self.ranked(query), self._groups, len(self.chunks))
        best = ranked[:top_k]
        has_advice = any(self.chunks[index]["kind"] == ADVICE for index, _ in best)
        # Só com TF-IDF, uma SMS sem palavras em comum com nenhum conselho («Ok, chego às 8») recebe o primeiro.
        any_advice = next(((index, 0.0) for index, chunk in enumerate(self.chunks) if chunk["kind"] == ADVICE), None)
        best_advice = next(((index, score) for index, score in ranked if self.chunks[index]["kind"] == ADVICE),
                           any_advice)
        if not has_advice and best_advice is not None:
            best = [*best[:top_k - 1], best_advice]
        results = [(self.chunks[index], score) for index, score in best]
        return results


# --- Linha de comandos ------------------------------------------------------------------------

def main() -> None:
    arguments = sys.argv[1:]
    if not arguments:
        sys.exit('Uso: python3 -m rag.search "texto a pesquisar"   (ou --build)')
    searcher = ChunkSearcher.from_disk()
    if arguments == [BUILD_FLAG]:
        print(f"Base vetorial pronta: {len(searcher.chunks)} chunks em {config.VECTOR_DB_DIR}")
        return
    for chunk, score in searcher.retrieve(" ".join(arguments)):
        print(f"  {score:.3f}  {chunk['chunk_id']}  {chunk['organization']} · {chunk['title'][:60]}")
        print(f"         {chunk['source_url']}  [{chunk['start_char']}:{chunk['end_char']}]")


if __name__ == "__main__":
    main()
