"""Pesquisa vetorial (Chroma) sobre os chunks, com um embedder falso: os testes não precisam do modelo."""

import chromadb

from rag.search import CHROMA_SETTINGS, ChunkSearcher, collapse_results, collection_name
from tests import KeywordEmbedder


def chunk(chunk_id: str, text: str, kind: str = "alert", group: str | None = None) -> dict:
    return {"chunk_id": chunk_id, "doc_id": chunk_id, "title": "", "text": text, "kind": kind,
            "near_duplicate_group": group}


CHUNKS = [
    chunk("parcel", "encomenda retida na alfândega com taxa a pagar"),
    chunk("bank", "banco pede código de autorização da conta"),
    chunk("taxes", "dívida às finanças com penhora"),
    chunk("advice", "conselho: nunca partilhe códigos nem dados do cartão", kind="advice"),
]


def test_the_closest_chunk_comes_first():
    searcher = ChunkSearcher(CHUNKS, KeywordEmbedder())
    best_chunk, _ = searcher.retrieve("SMS sobre taxa de encomenda retida", top_k=2)[0]
    assert best_chunk["chunk_id"] == "parcel"


def test_an_advice_chunk_is_always_included():
    searcher = ChunkSearcher(CHUNKS, KeywordEmbedder())
    results = searcher.retrieve("encomenda retida com taxa", top_k=2)
    assert [found["kind"] for found, _ in results] == ["alert", "advice"]


def test_the_index_is_kept_on_disk_and_reused(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path), settings=CHROMA_SETTINGS)
    ChunkSearcher(CHUNKS, KeywordEmbedder(), client)
    ChunkSearcher(CHUNKS, KeywordEmbedder(), client)
    assert [found.name for found in client.list_collections()] == [collection_name(CHUNKS, KeywordEmbedder())]


def test_changed_chunks_replace_the_old_index(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path), settings=CHROMA_SETTINGS)
    ChunkSearcher(CHUNKS, KeywordEmbedder(), client)
    changed = [*CHUNKS[:-1], chunk("advice", "conselho novo", kind="advice")]
    ChunkSearcher(changed, KeywordEmbedder(), client)
    assert [found.name for found in client.list_collections()] == [collection_name(changed, KeywordEmbedder())]


def test_collapse_keeps_best_result_per_group():
    results = [(0, 0.9), (1, 0.8), (2, 0.7)]
    assert collapse_results(results, ["docA", "docA", "docB"], top_k=5) == [(0, 0.9), (2, 0.7)]
