"""Testes da preparação do corpus (sem rede nem modelos: usa pequenos HTML de exemplo)."""

from dataclasses import replace

import pytest

import config
from rag.ctt_page import (
    SmsTranscription,
    is_legitimate_ctt_message,
    is_phone_interface_text,
    parse_transcription_answer,
)
from rag.ingest import (
    ArticleParser,
    CttAlertsParser,
    assign_ids,
    jaccard_similarity,
    keep_from_marker,
    keep_until_marker,
    remove_duplicates,
    word_set,
)
from rag.sources import DocumentSpec, SourceSpec
from rag.text_utils import clean_text, defang_urls, drop_repeated_sentences

PAGE_URL = "https://www.ctt.pt/alertas"
SMS_IMAGE_URL = "https://www.ctt.pt/dA/1/sms.jpg"
SITE_IMAGE_URL = "https://www.ctt.pt/dA/2/site.jpg"

CTT_PAGE = """
<html><body>
  <div class="content">
    <h3>Características de uma comunicação fraudulenta</h3>
    <p>Sentido de urgência: mensagens alarmantes.</p>
  </div>
  <dl>
    <dd><a>01/07/2026 - SMS fraudulento sobre entrega suspensa</a>
        <div class="content"><p>SMS falsos sobre entregas suspensas.</p>
        <img src="/dA/1/sms.jpg"><img src="/dA/2/site.jpg"></div></dd>
    <dd><a>28/04/2026 - E-mail sobre entrega retida</a>
        <div class="content"><p>E-mails falsos sobre encomendas retidas.</p></div></dd>
  </dl>
</body></html>
"""

ARTICLE_PAGE = """
<html><body>
  <div class="artigo">Notícia sem relação. Smishing: o que é. Não clique em links. Não clique em links.</div>
  <div class="artigo">Direitos reservados.</div>
</body></html>
"""

LEGITIMATE_MESSAGE = "Apresente o codigo PIN 1234. Saiba mais em ctt.pt/t/DS123PT"
FRAUDULENT_MESSAGE = "Pague em https://falso.pt"

TRANSCRIPTIONS = {
    SMS_IMAGE_URL: SmsTranscription(
        is_sms=True,
        sender="CTT",
        messages=("Bloquear número", LEGITIMATE_MESSAGE, FRAUDULENT_MESSAGE),
    ),
    SITE_IMAGE_URL: SmsTranscription(is_sms=False, sender="", messages=()),
}


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CORPUS_RAW_DIR", tmp_path)
    return tmp_path


def make_source(parser: str, documents: tuple[DocumentSpec, ...], **options) -> SourceSpec:
    return SourceSpec(
        source_id="TST",
        organization="Entidade de teste",
        parser=parser,
        themes=("teste",),
        content_license="por verificar",
        documents=documents,
        **options,
    )


def parse_ctt_page(raw_dir, transcriptions=None):
    (raw_dir / "ctt.html").write_text(CTT_PAGE, encoding="utf-8")
    spec = DocumentSpec(url=PAGE_URL, file="ctt.html")
    source = make_source("ctt_alerts", (spec,))
    return CttAlertsParser(transcriptions or {}).parse(source, spec)


# --- Alertas CTT ------------------------------------------------------------------

def test_ctt_parser_keeps_only_sms_alerts_and_general_advice(raw_dir):
    titles = [document.title for document in parse_ctt_page(raw_dir)]

    assert "SMS fraudulento sobre entrega suspensa" in titles
    assert not any("E-mail" in title for title in titles)
    assert any("características" in title for title in titles)


def test_ctt_parser_converts_date_to_iso(raw_dir):
    sms_alert = parse_ctt_page(raw_dir)[0]
    assert sms_alert.publication_date == "2026-07-01"


def test_ctt_parser_labels_each_sms_and_defangs_fraudulent_links(raw_dir):
    sms_alert = parse_ctt_page(raw_dir, TRANSCRIPTIONS)[0]

    assert "Exemplo de SMS fraudulenta (remetente «CTT»): «Pague em hxxps://falso[.]pt»" in sms_alert.text
    assert f"Mensagem legítima dos CTT mostrada para comparação (remetente «CTT»): «{LEGITIMATE_MESSAGE}»" in sms_alert.text
    assert "Bloquear número" not in sms_alert.text


def test_only_messages_linking_to_ctt_pt_are_legitimate():
    assert is_legitimate_ctt_message(LEGITIMATE_MESSAGE)
    assert not is_legitimate_ctt_message(FRAUDULENT_MESSAGE)
    assert not is_legitimate_ctt_message("Atualize em ctt.pacotec.qpon/pt")   # «ctt.pt» no meio não conta
    assert not is_legitimate_ctt_message("A sua encomenda está retida.")      # sem link: não se presume legítima


def test_phone_interface_text_is_detected():
    assert is_phone_interface_text("Esta mensagem é de um número não guardado. Tenha cuidado.")
    assert not is_phone_interface_text(FRAUDULENT_MESSAGE)


# --- Páginas e texto --------------------------------------------------------------

def test_article_parser_applies_selector_markers_and_drops_repeats(raw_dir):
    (raw_dir / "artigo.html").write_text(ARTICLE_PAGE, encoding="utf-8")
    spec = DocumentSpec(url="https://exemplo.pt", file="artigo.html", title="Artigo",
                        publication_date="2026-01-01", start_marker="Smishing")
    source = make_source("article", (spec,), content_selector="div.artigo", stop_marker="Direitos reservados")

    document = ArticleParser().parse(source, spec)[0]

    assert document.text == "Smishing: o que é. Não clique em links."


def test_document_themes_override_source_themes(raw_dir):
    (raw_dir / "artigo.html").write_text(ARTICLE_PAGE, encoding="utf-8")
    spec = DocumentSpec(url="https://exemplo.pt", file="artigo.html", title="Artigo", themes=("bancos",))
    source = make_source("article", (spec,), content_selector="div.artigo")

    document = ArticleParser().parse(source, spec)[0]

    assert document.themes == ("bancos",)


def test_markers_leave_text_unchanged_when_absent():
    text = "Texto sem marcadores."
    assert keep_from_marker(text, "inexistente") == text
    assert keep_until_marker(text, None) == text


def test_clean_text_removes_icon_and_invisible_characters():
    assert clean_text(" SMS​  falso\n") == "SMS falso"


def test_drop_repeated_sentences_keeps_first_occurrence():
    assert drop_repeated_sentences("Legenda. Legenda. Texto.") == "Legenda. Texto."


def test_defang_urls_makes_links_inert():
    assert defang_urls("Aceda a https://ctt-falso.com/pt já") == "Aceda a hxxps://ctt-falso[.]com/pt já"


# --- Deduplicação e IDs -----------------------------------------------------------

def test_jaccard_similarity_bounds():
    words = word_set("sms falso sobre encomenda")
    assert jaccard_similarity(words, words) == 1.0
    assert jaccard_similarity(words, word_set("banco conta bloqueada")) == 0.0


def test_remove_duplicates_keeps_most_recent_version(raw_dir):
    original = parse_ctt_page(raw_dir)[0]
    older_copy = replace(original, publication_date="2024-01-01")

    kept = remove_duplicates([older_copy, original])

    assert kept == [original]


def test_assign_ids_numbers_documents_per_source_and_year(raw_dir):
    documents = assign_ids(parse_ctt_page(raw_dir))
    doc_ids = sorted(document.doc_id for document in documents)

    assert doc_ids == ["TST-0000-001", "TST-2026-001"]


# --- Resposta do modelo de visão ----------------------------------------------------

def test_parse_transcription_answer_accepts_json_inside_code_fence():
    answer = '```json\n{"is_sms": true, "sender": "_CTT_", "messages": ["Olá"]}\n```'
    assert parse_transcription_answer(answer) == SmsTranscription(True, "_CTT_", ("Olá",))


def test_parse_transcription_answer_rejects_invalid_json():
    assert parse_transcription_answer("não sei ler esta imagem") is None
