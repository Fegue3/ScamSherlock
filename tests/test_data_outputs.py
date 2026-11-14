"""Integração sobre o corpus REAL (`python3 -m scripts.corpus.build_corpus`).

Saltados se o corpus ainda não tiver sido construído (p. ex. num clone sem `data/corpus/`).
"""

import socket

import pytest

import config
from core.io_utils import read_jsonl
from rag.sources import load_sources

GENERATED_FILES = (config.CORPUS_DOCUMENTS_PATH, config.CHUNKS_PATH)

pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in GENERATED_FILES),
    reason="corpus não construído: correr python3 -m scripts.corpus.build_corpus",
)


@pytest.fixture(scope="module")
def documents():
    return read_jsonl(config.CORPUS_DOCUMENTS_PATH)


@pytest.fixture(scope="module")
def chunks():
    return read_jsonl(config.CHUNKS_PATH)


def test_every_manifest_file_is_in_the_corpus(documents):
    processed_files = {document["source_file"] for document in documents}
    manifest_files = {spec.file for source in load_sources() for spec in source.documents}
    assert manifest_files == processed_files


def test_chunks_point_to_existing_documents_and_match_their_text(documents, chunks):
    by_id = {document["doc_id"]: document for document in documents}
    for chunk in chunks:
        document = by_id[chunk["doc_id"]]
        assert document["text"][chunk["start_char"]:chunk["end_char"]] == chunk["text"]
        assert document["duplicate_of"] is None


class NetworkBlocked(RuntimeError):
    pass


def _refuse_network(*arguments, **keyword_arguments):
    raise NetworkBlocked("tentativa de acesso à rede durante a construção offline")


def test_offline_build_has_no_errors_and_is_repeatable(monkeypatch):
    """Sem rede: 0 erros de validação, e correr duas vezes dá ficheiros iguais (nada duplicado)."""
    monkeypatch.setattr(socket.socket, "connect", _refuse_network)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse_network)
    from scripts.corpus.build_corpus import build_offline

    first_errors = build_offline()
    first_contents = [path.read_text(encoding="utf-8") for path in GENERATED_FILES]
    build_offline()
    second_contents = [path.read_text(encoding="utf-8") for path in GENERATED_FILES]

    assert first_errors == []
    assert first_contents == second_contents
