"""Interface: o relatório mostra o que foi combinado, nunca torna links clicáveis, e a página funciona."""

import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import config
from app import report_html
from core.analysis import Analysis, SmsAnalyser
from core.llm_local import TextGenerator
from rag.search import ChunkSearcher
from tests import KeywordEmbedder

EXCERPT = {"chunk_id": "CTT-A-C001", "doc_id": "CTT-A", "text": "Encomenda retida, taxa a pagar.",
           "title": "Alerta <b>falso</b>", "organization": "CTT", "publication_date": "2025-01-01",
           "near_duplicate_group": None, "source_url": "https://www.ctt.pt/alertas", "kind": "alert"}


def test_report_has_verdict_reasons_action_and_sources_without_live_links():
    analysis = Analysis("fraudulent", "Pede para abrir https://ctt-taxas.info/pt.", "Não abra o link.",
                        ["CTT-A-C001"], [EXCERPT], ["Citações removidas: ['9']"])
    page = report_html(analysis, 2.0)
    for expected in ("Sinais compatíveis com fraude", "Porquê", "O que fazer", "Fontes", "Abrir o alerta original",
                     "Encomenda retida, taxa a pagar.", "Aviso da verificação"):
        assert expected in page
    assert 'href="https://ctt-taxas.info' not in page          # o link da SMS é só texto
    assert "&lt;b&gt;falso&lt;/b&gt;" in page                  # HTML vindo dos dados é escapado
    assert page.count("<a ") == 1                               # o único link é o do alerta original


class TooLongGenerator(TextGenerator):
    def generate(self, messages):
        raise ValueError("A mensagem é demasiado longa para o modelo.")


class BrokenGenerator(TextGenerator):
    def generate(self, messages):
        raise RuntimeError("llama_decode returned -3")


class FraudAnswerGenerator(TextGenerator):
    def generate(self, messages):
        return json.dumps({"verdict": "fraudulent", "explanation": "x", "citations": ["1"], "recommendation": "y"})


@pytest.fixture(autouse=True)
def fresh_cache():
    """O analisador fica em `st.cache_resource`: cada teste tem de começar sem o do teste anterior."""
    st.cache_resource.clear()


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setattr(SmsAnalyser, "from_disk",
                        classmethod(lambda cls: cls(FraudAnswerGenerator(), ChunkSearcher.hybrid([EXCERPT], KeywordEmbedder()))))
    return AppTest.from_file(str(config.ROOT / "app.py")).run()


def test_flow_input_then_report_then_back(app):
    app.text_area(key="sms").input("A sua encomenda está retida. Pague a taxa.")
    app.button(key="analisar").click().run()
    assert not app.exception and not app.error
    assert app.session_state["screen"] == "result"
    app.button(key="voltar").click().run()
    assert app.session_state["screen"] == "input"
    assert app.text_area(key="sms") is not None


def test_example_button_goes_straight_to_the_report(app):
    example_button = next(button for button in app.button if button.label == "Código MB WAY")
    example_button.click().run()
    assert not app.exception
    assert "MB WAY" in app.session_state["sms_text"]
    assert app.session_state["screen"] == "result"


def test_empty_sms_stays_on_the_input_with_an_error(app):
    app.button(key="analisar").click().run()
    assert "vazia" in app.error[0].value
    assert app.text_area(key="sms") is not None          # continua no ecrã de entrada


def test_a_failed_analysis_goes_back_to_the_input_with_the_error(monkeypatch):
    monkeypatch.setattr(SmsAnalyser, "from_disk",
                        classmethod(lambda cls: cls(TooLongGenerator(), ChunkSearcher.hybrid([EXCERPT], KeywordEmbedder()))))
    app = AppTest.from_file(str(config.ROOT / "app.py")).run()
    app.text_area(key="sms").input("🚨" * 50)
    app.button(key="analisar").click().run()
    assert not app.exception
    assert "demasiado longa" in app.error[0].value
    assert app.session_state["screen"] == "input"


def test_an_unexpected_model_error_goes_back_to_the_input(monkeypatch):
    monkeypatch.setattr(SmsAnalyser, "from_disk",
                        classmethod(lambda cls: cls(BrokenGenerator(), ChunkSearcher.hybrid([EXCERPT], KeywordEmbedder()))))
    app = AppTest.from_file(str(config.ROOT / "app.py")).run()
    app.text_area(key="sms").input("Pague em ctt-taxa.cfd/pt")
    app.button(key="analisar").click().run()
    assert not app.exception
    assert "erro no modelo" in app.error[0].value
    assert app.session_state["screen"] == "input"
