"""Ingestão offline do corpus: `data/corpus/raw/` → `data/corpus/documents.jsonl`.

Para cada fonte do manifesto, um parser extrai o texto e os metadados de cada documento.
Nos alertas CTT junta-se o texto das SMS de exemplo transcrito das imagens (se existir).
Depois removem-se reformulações (só nas fontes marcadas) e atribuem-se IDs `<FONTE>-<AAAA>-<NNN>`.
Só lê ficheiros locais: funciona sem Internet.

Uso:
    python3 -m rag.ingest
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

import pymupdf

import config
from rag.ctt_page import (
    CttAlert,
    SmsTranscription,
    find_sms_alerts,
    is_legitimate_ctt_message,
    is_phone_interface_text,
    load_transcriptions,
)
from rag.sources import DocumentSpec, SourceSpec, load_sources
from rag.text_utils import clean_text, defang_urls, drop_repeated_sentences, read_html

WORD = re.compile(r"\w+")

# Dois documentos com ≥70% das palavras em comum (Jaccard) são o mesmo alerta reformulado.
# Valor escolhido a olhar para os alertas CTT: 0,7 junta reformulações e mantém temas distintos.
NEAR_DUPLICATE_SIMILARITY = 0.7

PENDING_DOC_ID = ""
UNDATED_YEAR = "0000"
DOC_NUMBER_DIGITS = 3

CTT_GENERAL_ADVICE_HEADING = "Características de uma comunicação fraudulenta"
CTT_GENERAL_ADVICE_TITLE = "Alertas de phishing CTT: características de uma comunicação fraudulenta e como proceder"


@dataclass(frozen=True)
class CorpusDocument:
    doc_id: str
    source_id: str
    title: str
    organization: str
    publication_date: str | None
    source_url: str
    retrieved_at: str
    content_license: str
    themes: tuple[str, ...]
    text: str


# --- Funções de apoio -----------------------------------------------------------

def keep_from_marker(text: str, marker: str | None) -> str:
    """Remove tudo antes de `marker` (p. ex. uma notícia antiga no topo da página)."""
    if marker is None or marker not in text:
        return text
    marker_position = text.index(marker)
    return text[marker_position:]


def keep_until_marker(text: str, marker: str | None) -> str:
    """Remove tudo a partir de `marker` (p. ex. o rodapé legal de um site)."""
    if marker is None or marker not in text:
        return text
    marker_position = text.index(marker)
    return text[:marker_position].strip()


def trim_to_useful_text(raw_text: str, source: SourceSpec, spec: DocumentSpec) -> str:
    """Limpa o texto, corta cabeçalho/rodapé do site e remove frases repetidas."""
    start_marker = spec.start_marker or source.start_marker
    text = keep_from_marker(clean_text(raw_text), start_marker)
    text = keep_until_marker(text, source.stop_marker)
    return drop_repeated_sentences(text)


def file_date(path: Path) -> str:
    """Data em que o ficheiro foi descarregado (usada como `retrieved_at`)."""
    modified_timestamp = path.stat().st_mtime
    return date.fromtimestamp(modified_timestamp).isoformat()


def build_document(source: SourceSpec, spec: DocumentSpec, title: str,
                   publication_date: str | None, text: str) -> CorpusDocument:
    return CorpusDocument(
        doc_id=PENDING_DOC_ID,
        source_id=source.source_id,
        title=title,
        organization=source.organization,
        publication_date=publication_date,
        source_url=spec.url,
        retrieved_at=file_date(spec.raw_path),
        content_license=source.content_license,
        themes=spec.themes or source.themes,
        text=text,
    )


def describe_sms_message(message: str, sender: str) -> str:
    """Frase com o texto de uma SMS da captura, rotulada como fraudulenta ou legítima.

    Os links das fraudulentas são desarmados (conteúdo malicioso); os de ctt.pt ficam como estão.
    """
    sender_note = f" (remetente «{sender}»)" if sender else ""
    if is_legitimate_ctt_message(message):
        return f"Mensagem legítima dos CTT mostrada para comparação{sender_note}: «{message}»"
    return f"Exemplo de SMS fraudulenta{sender_note}: «{defang_urls(message)}»"


def describe_sms_examples(transcription: SmsTranscription) -> list[str]:
    descriptions = []
    for raw_message in transcription.messages:
        message = clean_text(raw_message)
        if message and not is_phone_interface_text(message):
            descriptions.append(describe_sms_message(message, transcription.sender))
    return descriptions


# --- Parsers --------------------------------------------------------------------

class SourceParser(ABC):
    """Extrai documentos de um ficheiro descarregado de uma fonte."""

    @abstractmethod
    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[CorpusDocument]:
        ...


class ArticleParser(SourceParser):
    """Uma página = um documento. Título e data vêm do manifesto; o texto, do seletor CSS."""

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[CorpusDocument]:
        soup = read_html(spec.raw_path)
        content_blocks = soup.select(source.content_selector)
        raw_text = " ".join(block.get_text(" ") for block in content_blocks)
        text = trim_to_useful_text(raw_text, source, spec)
        document = build_document(source, spec, spec.title, spec.publication_date, text)
        return [document]


class PdfParser(SourceParser):
    """Um PDF = um documento. Título e data vêm do manifesto."""

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[CorpusDocument]:
        with pymupdf.open(spec.raw_path) as pdf:
            raw_text = " ".join(page.get_text() for page in pdf)
        text = trim_to_useful_text(raw_text, source, spec)
        document = build_document(source, spec, spec.title, spec.publication_date, text)
        return [document]


class CttAlertsParser(SourceParser):
    """Um documento por alerta CTT sobre SMS (com as SMS de exemplo) + um com os conselhos gerais."""

    def __init__(self, transcriptions: dict[str, SmsTranscription]):
        self._transcriptions = transcriptions

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[CorpusDocument]:
        soup = read_html(spec.raw_path)
        documents = []
        for alert in find_sms_alerts(soup, spec.url):
            text = self._text_with_sms_examples(alert)
            documents.append(build_document(source, spec, alert.title, alert.publication_date, text))
        documents.append(self._parse_general_advice(soup, source, spec))
        return documents

    def _text_with_sms_examples(self, alert: CttAlert) -> str:
        sentences = [alert.text]
        for image_url in alert.image_urls:
            transcription = self._transcriptions.get(image_url)
            if transcription is not None and transcription.is_sms:
                sentences.extend(describe_sms_examples(transcription))
        return " ".join(sentences)

    @staticmethod
    def _parse_general_advice(soup, source: SourceSpec, spec: DocumentSpec) -> CorpusDocument:
        heading = soup.find("h3", string=CTT_GENERAL_ADVICE_HEADING)
        section = heading.find_parent("div", class_="content")
        text = clean_text(section.get_text(" "))
        return build_document(source, spec, CTT_GENERAL_ADVICE_TITLE, None, text)


def build_parsers() -> dict[str, SourceParser]:
    transcriptions = load_transcriptions(config.CTT_SMS_TRANSCRIPTIONS_PATH)
    return {
        "article": ArticleParser(),
        "pdf": PdfParser(),
        "ctt_alerts": CttAlertsParser(transcriptions),
    }


# --- Deduplicação e IDs -----------------------------------------------------------

def word_set(text: str) -> set[str]:
    words = WORD.findall(text.lower())
    return set(words)


def jaccard_similarity(first_words: set[str], second_words: set[str]) -> float:
    """Proporção de palavras em comum: 1 = mesmas palavras, 0 = nenhuma em comum."""
    union = first_words | second_words
    if not union:
        return 0.0
    intersection = first_words & second_words
    return len(intersection) / len(union)


def is_near_duplicate(words: set[str], kept_word_sets: list[set[str]]) -> bool:
    for kept_words in kept_word_sets:
        if jaccard_similarity(words, kept_words) >= NEAR_DUPLICATE_SIMILARITY:
            return True
    return False


def publication_date_or_undated(document: CorpusDocument) -> str:
    return document.publication_date or UNDATED_YEAR


def remove_duplicates(documents: list[CorpusDocument]) -> list[CorpusDocument]:
    """Remove alertas repetidos ou reformulados, mantendo a versão mais recente."""
    kept_documents = []
    kept_word_sets = []
    for document in sorted(documents, key=publication_date_or_undated, reverse=True):
        words = word_set(document.text)
        if is_near_duplicate(words, kept_word_sets):
            continue
        kept_documents.append(document)
        kept_word_sets.append(words)
    return kept_documents


def publication_year(document: CorpusDocument) -> str:
    if document.publication_date is None:
        return UNDATED_YEAR
    return document.publication_date[:4]


def assign_ids(documents: list[CorpusDocument]) -> list[CorpusDocument]:
    """IDs estáveis `<FONTE>-<AAAA>-<NNN>`, numerados por ordem cronológica."""
    groups = defaultdict(list)
    for document in sorted(documents, key=publication_date_or_undated):
        groups[(document.source_id, publication_year(document))].append(document)

    documents_with_ids = []
    for (source_id, year), group in groups.items():
        for number, document in enumerate(group, start=1):
            doc_id = f"{source_id}-{year}-{number:0{DOC_NUMBER_DIGITS}d}"
            documents_with_ids.append(replace(document, doc_id=doc_id))
    return documents_with_ids


# --- Pipeline ---------------------------------------------------------------------

def parse_source(source: SourceSpec, parser: SourceParser) -> list[CorpusDocument]:
    documents = []
    for spec in source.documents:
        if not spec.raw_path.is_file():
            print(f"[FALTA] {spec.file}: correr primeiro scripts/corpus/fetch_corpus.py")
            continue
        documents.extend(parser.parse(source, spec))
    return documents


def select_documents(source: SourceSpec, documents: list[CorpusDocument]) -> list[CorpusDocument]:
    """Só fontes marcadas no manifesto perdem reformulações; as outras foram escolhidas à mão."""
    if not source.remove_near_duplicates:
        return documents
    return remove_duplicates(documents)


def write_documents(documents: list[CorpusDocument], output_path: Path) -> None:
    lines = [json.dumps(asdict(document), ensure_ascii=False) for document in documents]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(parsed_count: int, documents: list[CorpusDocument]) -> None:
    per_source = Counter(document.source_id for document in documents)
    per_theme = Counter(theme for document in documents for theme in document.themes)
    removed_count = parsed_count - len(documents)
    print(f"Extraídos: {parsed_count} · repetidos removidos: {removed_count} · finais: {len(documents)}")
    print("Por fonte:", dict(per_source.most_common()))
    print("Por tema: ", dict(per_theme.most_common()))


def main() -> None:
    parsers = build_parsers()
    parsed_count = 0
    selected_documents = []
    for source in load_sources():
        source_documents = parse_source(source, parsers[source.parser])
        parsed_count += len(source_documents)
        selected_documents.extend(select_documents(source, source_documents))

    documents = assign_ids(selected_documents)
    write_documents(documents, config.CORPUS_DOCUMENTS_PATH)

    print_summary(parsed_count, documents)
    print(f"Guardado em {config.CORPUS_DOCUMENTS_PATH}")


if __name__ == "__main__":
    main()
