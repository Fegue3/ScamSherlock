"""Pesquisa (TF-IDF, Chroma e híbrida) sobre os chunks, com um embedder falso: os testes não precisam do modelo."""

import chromadb

import pytest

from rag.search import CHROMA_SETTINGS, ChunkSearcher, collapse_results, collection_name, reciprocal_rank_fusion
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


@pytest.mark.parametrize("mode", ["hybrid", "tfidf", "embeddings"])
def test_every_mode_finds_the_closest_chunk(mode):
    searcher = ChunkSearcher(CHUNKS, KeywordEmbedder(), mode=mode)
    best_chunk, _ = searcher.retrieve("SMS sobre taxa de encomenda retida", top_k=2)[0]
    assert best_chunk["chunk_id"] == "parcel"


def test_tfidf_ignores_accents():
    searcher = ChunkSearcher(CHUNKS, KeywordEmbedder(), mode="tfidf")
    best_chunk, _ = searcher.retrieve("divida as financas", top_k=2)[0]
    assert best_chunk["chunk_id"] == "taxes"


def test_tfidf_still_gives_an_advice_when_no_word_matches():
    searcher = ChunkSearcher(CHUNKS, KeywordEmbedder(), mode="tfidf")
    results = searcher.retrieve("ok chego as 8", top_k=2)
    assert [found["kind"] for found, _ in results] == ["advice"]


def test_fusion_rewards_agreement_between_rankings():
    tfidf = [(0, 0.9), (1, 0.5)]
    embeddings = [(1, 0.8), (2, 0.7), (0, 0.1)]
    fused = [index for index, _ in reciprocal_rank_fusion([tfidf, embeddings], k=60)]
    assert fused == [1, 0, 2]


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        ChunkSearcher(CHUNKS, KeywordEmbedder(), mode="bm25")
