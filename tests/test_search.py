"""Pesquisa híbrida (TF-IDF + Chroma) sobre os chunks, com um embedder falso: os testes não precisam do modelo."""

import chromadb

from rag.search import (CHROMA_SETTINGS, ChunkSearcher, FusedRetriever, TfidfRetriever, chunk_text, collapse_results,
                        collection_name, reciprocal_rank_fusion)
from tests import KeywordEmbedder

RRF_K = 60


def chunk(chunk_id: str, text: str, kind: str = "alert", group: str | None = None) -> dict:
    return {"chunk_id": chunk_id, "doc_id": chunk_id, "title": "", "text": text, "kind": kind,
            "near_duplicate_group": group}


CHUNKS = [
    chunk("parcel", "encomenda retida na alfândega com taxa a pagar"),
    chunk("bank", "banco pede código de autorização da conta"),
    chunk("taxes", "dívida às finanças com penhora"),
    chunk("advice", "conselho: nunca partilhe códigos nem dados do cartão", kind="advice"),
]
TEXTS = [chunk_text(found) for found in CHUNKS]


class FixedRetriever:
    """Devolve sempre o mesmo ranking."""

    def __init__(self, ranking: list[tuple[int, float]]):
        self._ranking = ranking

    def ranked(self, query: str) -> list[tuple[int, float]]:
        return self._ranking


# --- ChunkSearcher ----------------------------------------------------------------------------

def test_the_closest_chunk_comes_first():
    searcher = ChunkSearcher.hybrid(CHUNKS, KeywordEmbedder())
    best_chunk, _ = searcher.retrieve("SMS sobre taxa de encomenda retida", top_k=2)[0]
    assert best_chunk["chunk_id"] == "parcel"


def test_an_advice_chunk_is_always_included():
    searcher = ChunkSearcher.hybrid(CHUNKS, KeywordEmbedder())
    results = searcher.retrieve("encomenda retida com taxa", top_k=2)
    assert [found["kind"] for found, _ in results] == ["alert", "advice"]


def test_the_searcher_keeps_the_order_of_its_retriever():
    searcher = ChunkSearcher(CHUNKS, FixedRetriever([(2, 0.9), (0, 0.5), (3, 0.1)]))
    assert [found["chunk_id"] for found, _ in searcher.retrieve("qualquer", top_k=3)] == ["taxes", "parcel", "advice"]


def test_collapse_keeps_best_result_per_group():
    results = [(0, 0.9), (1, 0.8), (2, 0.7)]
    assert collapse_results(results, ["docA", "docA", "docB"], top_k=5) == [(0, 0.9), (2, 0.7)]


# --- Base vetorial ----------------------------------------------------------------------------

def test_the_index_is_kept_on_disk_and_reused(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path), settings=CHROMA_SETTINGS)
    ChunkSearcher.hybrid(CHUNKS, KeywordEmbedder(), client)
    ChunkSearcher.hybrid(CHUNKS, KeywordEmbedder(), client)
    assert [found.name for found in client.list_collections()] == [collection_name(TEXTS, KeywordEmbedder())]


def test_changed_chunks_replace_the_old_index(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path), settings=CHROMA_SETTINGS)
    ChunkSearcher.hybrid(CHUNKS, KeywordEmbedder(), client)
    changed = [*CHUNKS[:-1], chunk("advice", "conselho novo", kind="advice")]
    ChunkSearcher.hybrid(changed, KeywordEmbedder(), client)
    changed_texts = [chunk_text(found) for found in changed]
    assert [found.name for found in client.list_collections()] == [collection_name(changed_texts, KeywordEmbedder())]


# --- TF-IDF -----------------------------------------------------------------------------------

def test_tfidf_ignores_accents():
    best_index, _ = TfidfRetriever(TEXTS).ranked("divida as financas")[0]
    assert CHUNKS[best_index]["chunk_id"] == "taxes"


def test_tfidf_leaves_out_texts_without_shared_words():
    ranked_ids = [CHUNKS[index]["chunk_id"] for index, _ in TfidfRetriever(TEXTS).ranked("penhora")]
    assert ranked_ids == ["taxes"]


# --- Fusão ------------------------------------------------------------------------------------

def test_fusion_rewards_agreement_between_rankings():
    tfidf = [(0, 0.9), (1, 0.5)]
    embeddings = [(1, 0.8), (2, 0.7), (0, 0.1)]
    fused = [index for index, _ in reciprocal_rank_fusion([tfidf, embeddings], k=RRF_K)]
    assert fused == [1, 0, 2]


def test_fused_retriever_joins_every_retriever():
    retriever = FusedRetriever([FixedRetriever([(0, 1.0)]), FixedRetriever([(1, 1.0)])], k=RRF_K)
    assert {index for index, _ in retriever.ranked("qualquer")} == {0, 1}
