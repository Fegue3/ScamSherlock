"""Construção do corpus: extração HTML/PDF, limpeza, documentos e chunks (fixtures pequenas, sem rede)."""

import pymupdf
import pytest
from bs4 import BeautifulSoup

import config
from rag.chunking import ChunkingParameters, chunk_document, sentence_spans, validate_chunks
from rag.ctt_page import SmsTranscription, parse_transcription_answer
from rag.extraction import (
    HEADING,
    LIST_ITEM,
    PARAGRAPH,
    TextBlock,
    assemble,
    clean_blocks,
    html_to_blocks,
    join_lines,
    normalize_text,
    pdf_to_blocks,
)
from rag.ingest import ArticleParser, CttAlertsParser, build_document, doc_id, mark_duplicates
from rag.sources import DocumentSpec, SourceSpec

PAGE_RATIO = 0.5
MIN_PAGES = 2
THRESHOLD = 0.7
SMALL = ChunkingParameters(target_chars=120, max_chars=200, overlap_chars=60, min_chars=20)

CTT_PAGE = """
<html><body>
  <div class="content"><h3>Características de uma comunicação fraudulenta</h3><ul><li>Urgência</li></ul></div>
  <dl>
    <dd><a>01/07/2026 - SMS fraudulento sobre entrega suspensa</a>
        <div class="content"><p>SMS falsos sobre entregas suspensas.</p><img src="/dA/1/sms.jpg"></div></dd>
    <dd><a>28/04/2026 - E-mail sobre entrega retida</a><div class="content"><p>E-mail.</p></div></dd>
  </dl>
</body></html>
"""
ARTICLE_PAGE = """
<html><body>
  <div class="artigo"><div class="artigo"><p>Notícia antiga. Smishing: o que é.</p><ul><li>Não clique</li></ul></div></div>
  <div class="artigo"><p>Voltar</p><p>Direitos reservados.</p></div>
</body></html>
"""


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CORPUS_RAW_DIR", tmp_path)
    return tmp_path


def make_source(source_id: str, parser: str, spec: DocumentSpec, **options) -> SourceSpec:
    return SourceSpec(source_id, "Entidade", parser, ("entregas",), "por verificar", (spec,), **options)


# --- HTML e limpeza ----------------------------------------------------------------------------

def test_html_keeps_headings_paragraphs_and_lists_without_buttons():
    soup = BeautifulSoup("<div><h2>Como funciona</h2><p>Primeiro <b>passo</b>.</p><button>Mostrar</button>"
                         "<ul><li>Um</li><li>Dois</li></ul></div>", "html.parser")
    blocks = html_to_blocks([soup.div])
    assert [block.kind for block in blocks] == [HEADING, PARAGRAPH, LIST_ITEM, LIST_ITEM]
    assert blocks[1].text == "Primeiro passo."


def test_article_with_nested_selector_markers_and_navigation(raw_dir):
    (raw_dir / "artigo.html").write_text(ARTICLE_PAGE, encoding="utf-8")
    spec = DocumentSpec(url="https://exemplo.pt", file="artigo.html", title="Artigo", start_marker="Smishing")
    source = make_source("BCP", "article", spec, content_selector="div.artigo", stop_marker="Direitos reservados")

    extracted = ArticleParser().parse(source, spec)[0]
    document = build_document(source, spec, extracted)

    assert document["text"] == "Smishing: o que é.\n\n- Não clique"   # uma vez, sem «Voltar» nem rodapé


def test_normalization_preserves_portuguese_text():
    assert normalize_text("ação «citação»​  fim .") == "ação «citação» fim."


def test_clean_blocks_removes_repeats_and_trailing_headings():
    blocks = [TextBlock(PARAGRAPH, "Texto."), TextBlock(PARAGRAPH, "Texto."), TextBlock(PARAGRAPH, "."),
              TextBlock(HEADING, "Partilhar")]
    assert [block.text for block in clean_blocks(blocks, set(), None, None)] == ["Texto."]


def test_assemble_records_block_offsets():
    text, spans = assemble([TextBlock(HEADING, "Título"), TextBlock(LIST_ITEM, "um"), TextBlock(LIST_ITEM, "dois")])
    assert text == "Título\n\n- um\n- dois"
    assert [text[start:end] for _kind, start, end, _page in spans] == ["Título", "- um", "- dois"]


# --- PDF --------------------------------------------------------------------------------------

def test_hyphenation_is_undone_but_pronouns_keep_the_hyphen():
    assert join_lines("uma falsa urgên-", "cia") == "uma falsa urgência"
    assert join_lines("atualizam regularmen-", "te") == "atualizam regularmente"
    assert join_lines("pedindo-", "lhe dinheiro") == "pedindo-lhe dinheiro"


def test_pdf_drops_repeated_headers_and_keeps_pages(tmp_path):
    path = tmp_path / "teste.pdf"
    document = pymupdf.open()
    for body in ("Primeiro parágrafo da página um.", "Segundo parágrafo da página dois."):
        page = document.new_page()
        page.insert_text((72, 30), "CABEÇALHO REPETIDO DA ENTIDADE")
        page.insert_text((72, 200), body)
    document.save(path)

    with pymupdf.open(path) as pdf:
        blocks = pdf_to_blocks(pdf, PAGE_RATIO, MIN_PAGES)

    assert [(block.text, block.page) for block in blocks] == [
        ("Primeiro parágrafo da página um.", 1), ("Segundo parágrafo da página dois.", 2)]


# --- Alertas CTT e documentos --------------------------------------------------------------------

def test_ctt_alerts_only_sms_with_images_and_general_advice(raw_dir):
    (raw_dir / "ctt.html").write_text(CTT_PAGE, encoding="utf-8")
    spec = DocumentSpec(url="https://www.ctt.pt/alertas", file="ctt.html")
    source = make_source("CTT", "ctt_alerts", spec)

    documents = [build_document(source, spec, extracted) for extracted in CttAlertsParser().parse(source, spec)]

    assert [document["title"][:20] for document in documents] == ["SMS fraudulento sobr", "Alertas de phishing "]
    assert documents[0]["publication_date"] == "2026-07-01"
    assert documents[0]["image_urls"] == ["https://www.ctt.pt/dA/1/sms.jpg"]
    assert documents[0]["text"] == "SMS falsos sobre entregas suspensas."     # só o texto publicado


def test_doc_ids_are_stable():
    assert doc_id("CTT", "u", "SMS", "2026-07-01") == doc_id("CTT", "u", "SMS", "2026-07-01")
    assert doc_id("CTT", "u", "SMS", "2026-07-01").startswith("CTT-2026-07-01-")
    assert doc_id("CTT", "u", "SMS", None).startswith("CTT-0000-")


def document(identifier: str, source_id: str, text: str, date: str) -> dict:
    return {"doc_id": identifier, "source_id": source_id, "text": text, "publication_date": date,
            "duplicate_of": None, "near_duplicate_group": None}


def test_duplicates_are_flagged_not_removed():
    documents = [document("CTT-old", "CTT", "sms falso entrega suspensa atualize a morada", "2024-01-01"),
                 document("CTT-new", "CTT", "sms falso entrega suspensa atualize a morada", "2025-01-01"),
                 document("CTT-variant", "CTT", "sms falso entrega suspensa atualize a sua morada", "2023-01-01"),
                 document("BCP-x", "BCP", "sms falso entrega suspensa atualize a sua morada", "2023-01-01")]
    mark_duplicates(documents, THRESHOLD, grouped_sources={"CTT"})

    assert len(documents) == 4
    assert documents[0]["duplicate_of"] == "CTT-new"            # o mais recente é o original
    assert documents[2]["near_duplicate_group"] == "CTT-new"
    assert documents[3]["near_duplicate_group"] is None         # BCP não está marcado no manifesto


def test_transcription_answer_is_read_from_code_fence():
    answer = '```json\n{"is_sms": true, "sender": "CTT", "messages": ["Olá"]}\n```'
    assert parse_transcription_answer(answer) == SmsTranscription(True, "CTT", ("Olá",))
    assert parse_transcription_answer("não sei") is None
    assert parse_transcription_answer('{"is_sms": true, "messages": "Olá"}') is None   # texto, não lista


# --- Chunks -----------------------------------------------------------------------------------

LONG_PARAGRAPH = " ".join(f"Frase número {number} sobre fraude por SMS." for number in range(1, 15))


@pytest.fixture
def long_document():
    blocks = [TextBlock(HEADING, "Introdução"), TextBlock(PARAGRAPH, "Parágrafo de abertura."),
              TextBlock(HEADING, "Detalhes"), TextBlock(PARAGRAPH, LONG_PARAGRAPH, page=2)]
    text, spans = assemble(blocks)
    return {"doc_id": "DOC-1", "text": text, "blocks": spans, "title": "T", "organization": "O",
            "publication_date": None, "source_url": "u", "themes": [], "near_duplicate_group": None, "kind": "alert",
            "duplicate_of": None}


def test_chunks_are_exact_slices_with_page_and_section(long_document):
    chunks = chunk_document(long_document, SMALL)

    assert len(chunks) > 1
    assert validate_chunks(chunks, [long_document], SMALL) == []
    assert chunks[0]["chunk_id"] == "DOC-1-C001"
    assert chunks[-1]["section"] == "Detalhes"
    assert chunks[-1]["page"] == 2
    assert not any(chunk["text"].endswith("Detalhes") for chunk in chunks)   # título nunca fica sozinho no fim


def test_chunk_validation_catches_tampered_text(long_document):
    chunks = chunk_document(long_document, SMALL)
    chunks[0]["text"] = "inventado"
    assert validate_chunks(chunks, [long_document], SMALL)


def test_sentences_are_not_split_on_abbreviations():
    text = "Contacte a Av. Almirante Reis. Depois ligue."
    assert [text[start:end] for start, end in sentence_spans(text, 0, len(text))] == [
        "Contacte a Av. Almirante Reis.", "Depois ligue."]
