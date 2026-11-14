"""Links e SMS de teste (fixtures sintéticas, só para teste)."""

import pytest

from core.urls import find_urls, links_only_to_official_domains
from dataset.sms import build_sms, normalize_message, validate_sms
from rag.ctt_page import SmsTranscription

ALERT_IMAGE = "https://www.ctt.pt/dA/1/sms.jpg"
SITE_IMAGE = "https://www.ctt.pt/dA/2/site.jpg"
FRAUD_TEXT = "A sua encomenda foi retida. Atualize em ctt-taxas.com"
OFFICIAL_TEXT = "Apresente o codigo PIN 1234 na entrega. Saiba mais em ctt.pt/t/DS1PT"


# --- Links ---------------------------------------------------------------------------------------

def test_urls_with_and_without_scheme_and_official_domain():
    urls = {url.host: url for url in find_urls("Saiba mais em ctt.pt/t/DS1PT. Pague em https://ctt.pt-u.shop/x, ou is.gd/AbC.")}
    assert urls["ctt.pt"].official_for == "CTT"
    assert urls["ctt.pt-u.shop"].official_for is None
    assert urls["ctt.pt-u.shop"].raw == "https://ctt.pt-u.shop/x"     # sem a vírgula final
    assert "is.gd" in urls


def test_app_names_are_not_urls():
    assert find_urls("Ativou a aplicacao Autenticacao.gov no novo dispositivo") == []


def test_official_link_rule_needs_all_links_official():
    mixed = "Saiba mais em ctt.pt e pague em ctt-taxas.com"
    assert links_only_to_official_domains(find_urls(OFFICIAL_TEXT))
    assert not links_only_to_official_domains(find_urls(mixed))


# --- SMS --------------------------------------------------------------------------------------------

@pytest.fixture
def messages():
    transcriptions = {
        ALERT_IMAGE: SmsTranscription(True, "CTTEXPRESSO", (
            "Esta mensagem é de um número não guardado. Tenha cuidado.",
            OFFICIAL_TEXT,
            "A sua encomenda foi retida.\nAtualize em ctt-taxas.com",
            FRAUD_TEXT,
            "A encomenda encontra-se retida. Saiba mais em...",
        )),
        SITE_IMAGE: SmsTranscription(False, "", ()),
    }
    alert = {"doc_id": "CTT-2026-07-01-abc", "title": "SMS fraudulento", "publication_date": "2026-07-01",
             "image_urls": [ALERT_IMAGE, SITE_IMAGE]}
    return build_sms(transcriptions, [alert])


def test_interface_text_and_site_images_are_excluded(messages):
    assert len(messages) == 4
    assert all(message["conversation_size"] == 4 for message in messages)


def test_sms_have_no_class_only_a_suggestion(messages):
    assert validate_sms(messages) == []
    by_text = {message["text"]: message for message in messages}
    assert by_text[OFFICIAL_TEXT]["suggestion"]["label"] == "legitimate"
    assert by_text[FRAUD_TEXT]["suggestion"]["label"] == "fraudulent"
    assert by_text[FRAUD_TEXT]["doc_id"] == "CTT-2026-07-01-abc"


def test_copies_incomplete_messages_and_stable_ids(messages):
    copy = messages[2]
    assert copy["exact_duplicate_of"] == messages[1]["message_id"]   # a quebra de linha não conta
    assert "incomplete" in messages[3]["quality_flags"]
    assert len({message["message_id"] for message in messages}) == len(messages)


def test_normalization_keeps_accents_case_and_punctuation():
    assert normalize_message("  Olá,\nA sua  ENCOMENDA está retida! ") == "Olá, A sua ENCOMENDA está retida!"

