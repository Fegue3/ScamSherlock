"""Pesquisa sobre os chunks (a parte «R» do RAG): base de dados vetorial Chroma com embeddings do bge-m3.

Cada chunk é transformado num vetor (embedding) que representa o seu significado; a SMS também. A pesquisa devolve os
chunks cujo vetor está mais perto do da SMS (similaridade do cosseno), mesmo sem palavras em comum.
Tudo local: o modelo corre no llama-cpp e o Chroma guarda os vetores em disco (`config.VECTOR_DB_DIR`). O índice é
construído na 1.ª utilização e reaproveitado enquanto os chunks e o modelo forem os mesmos.

Uso:
    python3 -m rag.search "encomenda retida taxa alfandegária"
    python3 -m rag.search --build        # só constrói a base vetorial (o run.sh faz isto)
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings

import config
from core.io_utils import read_jsonl
from core.llm_local import ensure_model_file_exists
from rag.sources import ADVICE

# Sem telemetria: o Chroma não pode contactar ninguém (o sistema tem de funcionar sem Internet).
CHROMA_SETTINGS = Settings(anonymized_telemetry=False)
COSINE_SPACE = {"hnsw": {"space": "cosine"}}
BUILD_FLAG = "--build"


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
    """Pesquisa vetorial sobre os chunks: o índice é construído uma vez e reutilizado em cada SMS."""

    def __init__(self, chunks: list[dict], embedder: TextEmbedder, client: ClientAPI | None = None):
        """Sem `client`, a base vetorial fica só em memória (para os testes)."""
        self.chunks = chunks
        self._embedder = embedder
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
        """Todos os chunks, do mais parecido com a pergunta para o menos: (posição, similaridade do cosseno)."""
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
        best_advice = next(((index, score) for index, score in ranked if self.chunks[index]["kind"] == ADVICE), None)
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
