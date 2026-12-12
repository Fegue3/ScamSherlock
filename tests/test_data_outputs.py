"""Integração sobre o corpus REAL (`python3 -m scripts.corpus.build_corpus`).

Saltados se o corpus ainda não tiver sido construído (p. ex. num clone sem `data/corpus/`).
"""

import socket

import pytest

import config
from core.io_utils import read_jsonl
from scripts.evaluate import load_test_messages
from rag.sources import load_sources

GENERATED_FILES = (config.CORPUS_DOCUMENTS_PATH, config.CHUNKS_PATH)
MIN_SMS_CHARS_FOR_LEAK_CHECK = 30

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


@pytest.fixture(scope="module")
def messages():
    return load_test_messages()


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


def test_rag_index_does_not_contain_the_test_sms(chunks, messages):
    """PRD §3: as SMS de teste não podem estar no que o RAG pesquisa."""
    chunk_texts = [chunk["text"] for chunk in chunks]
    for message in messages:
        if len(message["text"]) >= MIN_SMS_CHARS_FOR_LEAK_CHECK:
            assert not any(message["text"] in text for text in chunk_texts), message["message_id"]


def test_ctt_sms_point_to_existing_alerts(documents, messages):
    """O `source_alert` das SMS CTT tem de existir no corpus, senão a pesquisa não pode ser medida."""
    doc_ids = {document["doc_id"] for document in documents}
    ctt_messages = [message for message in messages if message["doc_id"]]
    assert ctt_messages
    assert all(message["doc_id"] in doc_ids for message in ctt_messages)


class NetworkBlocked(RuntimeError):
    pass


def _refuse_network(*arguments, **keyword_arguments):
    raise NetworkBlocked("tentativa de acesso à rede durante a construção offline")


@pytest.mark.skipif(
    not any(config.CORPUS_RAW_DIR.glob("*")),
    reason="fontes descarregadas em falta (ficam fora do git): correr python3 -m scripts.corpus.fetch_corpus",
)
def test_offline_build_has_no_errors_and_is_repeatable(monkeypatch, tmp_path):
    """Sem rede: 0 erros de validação, e correr duas vezes dá ficheiros iguais (nada duplicado).

    Escreve numa pasta temporária: os testes nunca alteram o corpus que a aplicação e a avaliação usam.
    """
    output_names = ("CORPUS_DOCUMENTS_PATH", "CHUNKS_PATH")
    for name in output_names:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    built_files = [getattr(config, name) for name in output_names]
    monkeypatch.setattr(socket.socket, "connect", _refuse_network)
    monkeypatch.setattr(socket, "create_connection", _refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse_network)
    from scripts.corpus.build_corpus import build_offline

    first_errors = build_offline()
    first_contents = [path.read_text(encoding="utf-8") for path in built_files]
    build_offline()
    second_contents = [path.read_text(encoding="utf-8") for path in built_files]

    assert first_errors == []
    assert first_contents == second_contents
