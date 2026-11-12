"""Funções de texto partilhadas pela preparação do corpus."""

import re
from pathlib import Path

from bs4 import BeautifulSoup

HTML_PARSER = "html.parser"
# Caracteres sem valor textual: invisíveis (zero-width) e ícones de fontes (Área de Uso Privado).
NON_TEXT_CHARACTERS = re.compile(r"[\u200b\u200c\u200d\ufeff\ue000-\uf8ff]")
WHITESPACE = re.compile(r"\s+")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def clean_text(text: str) -> str:
    """Remove caracteres sem valor textual e junta espaços/quebras de linha num único espaço."""
    text_only = NON_TEXT_CHARACTERS.sub("", text)
    single_spaced = WHITESPACE.sub(" ", text_only)
    return single_spaced.strip()


def drop_repeated_sentences(text: str) -> str:
    """Remove frases repetidas (p. ex. a mesma legenda debaixo de várias imagens)."""
    seen_sentences = set()
    kept_sentences = []
    for sentence in SENTENCE_BOUNDARY.split(text):
        if sentence in seen_sentences:
            continue
        seen_sentences.add(sentence)
        kept_sentences.append(sentence)
    return " ".join(kept_sentences)


def defang_url(url: str) -> str:
    """`https://site.pt` → `hxxps://site[.]pt`: o domínio continua legível mas deixa de ser um link."""
    without_protocol_link = re.sub("^http", "hxxp", url, flags=re.IGNORECASE)
    return without_protocol_link.replace(".", "[.]")


def defang_urls(text: str) -> str:
    """Desarma todos os links de um texto não confiável (p. ex. uma SMS fraudulenta)."""
    return URL.sub(lambda match: defang_url(match.group()), text)


def read_html(path: Path) -> BeautifulSoup:
    html = path.read_text(encoding="utf-8", errors="ignore")
    return BeautifulSoup(html, HTML_PARSER)
