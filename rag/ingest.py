"""Ingestão offline do corpus: `data/corpus/raw/` + manifesto → `data/corpus/documents.jsonl`.

Para cada fonte do manifesto, um parser extrai blocos de texto (títulos, parágrafos, listas e,
nos PDF, a página). Os blocos são limpos e montados no texto final (`rag/extraction.py`).
O texto é só o que a fonte publicou: as SMS das capturas CTT (só em imagem) não entram,
para nunca estarem no índice do RAG se forem usadas como teste.

Nenhum documento é apagado por ser parecido com outro: cópias exatas ficam com `duplicate_of`
(e não geram chunks); reformulações do mesmo alerta (só nas fontes marcadas no manifesto)
ficam com `near_duplicate_group`, para a pesquisa não devolver cinco alertas iguais.

Uso:
    python3 -m rag.ingest
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import CountVectorizer

import config
from core.io_utils import short_hash, write_jsonl
from rag.ctt_page import GENERAL_ADVICE_TITLE, find_general_advice, find_sms_alerts
from rag.extraction import TextBlock, assemble, clean_blocks, html_to_blocks, pdf_to_blocks, read_html
from rag.sources import ADVICE, DocumentSpec, SourceSpec, load_sources

UNDATED = "0000"
DOC_ID_HASH_LENGTH = 6
# Blocos de navegação por fonte (só se remove um bloco cujo texto completo é um destes).
NAVIGATION_LINES = {"BCP": ("Voltar",)}


@dataclass(frozen=True)
class ExtractedDocument:
    title: str
    publication_date: str | None
    blocks: list[TextBlock]
    image_urls: tuple[str, ...] = ()
    kind: str | None = None        # None: usa o tipo do documento no manifesto


# --- Parsers --------------------------------------------------------------------------------

class SourceParser(ABC):
    """Extrai documentos de um ficheiro descarregado de uma fonte."""

    @abstractmethod
    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[ExtractedDocument]:
        ...


class ArticleParser(SourceParser):
    """Uma página = um documento. Título e data vêm do manifesto; o texto, do seletor CSS."""

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[ExtractedDocument]:
        elements = read_html(spec.raw_path).select(source.content_selector)
        document = ExtractedDocument(spec.title, spec.publication_date, html_to_blocks(elements))
        return [document]


class PdfParser(SourceParser):
    """Um PDF = um documento. Título e data vêm do manifesto."""

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[ExtractedDocument]:
        with pymupdf.open(spec.raw_path) as pdf:
            blocks = pdf_to_blocks(pdf, config.PDF_REPEATED_LINE_PAGE_RATIO, config.PDF_MIN_PAGES_FOR_REPEATED_LINES)
        document = ExtractedDocument(spec.title, spec.publication_date, blocks)
        return [document]


class CttAlertsParser(SourceParser):
    """Um documento por alerta CTT sobre SMS + um com os conselhos gerais da página."""

    def parse(self, source: SourceSpec, spec: DocumentSpec) -> list[ExtractedDocument]:
        soup = read_html(spec.raw_path)
        documents = []
        for alert in find_sms_alerts(soup, spec.url):
            blocks = html_to_blocks([alert.body])
            documents.append(ExtractedDocument(alert.title, alert.publication_date, blocks, alert.image_urls))
        advice = find_general_advice(soup)
        if advice is None:
            print(f"[AVISO] {spec.file}: secção de conselhos gerais não encontrada (o título mudou?)")
            return documents
        documents.append(ExtractedDocument(GENERAL_ADVICE_TITLE, None, html_to_blocks([advice]), kind=ADVICE))
        return documents


PARSERS: dict[str, SourceParser] = {
    "article": ArticleParser(),
    "pdf": PdfParser(),
    "ctt_alerts": CttAlertsParser(),
}


# --- Documentos -----------------------------------------------------------------------------

def file_date(path: Path) -> str:
    """Data em que o ficheiro foi descarregado (usada como `retrieved_at`)."""
    modified_timestamp = path.stat().st_mtime
    return date.fromtimestamp(modified_timestamp).isoformat()


def doc_id(source_id: str, source_url: str, title: str, publication_date: str | None) -> str:
    """`<FONTE>-<AAAA-MM-DD>-<hash>`: estável enquanto URL, título e data não mudarem."""
    date_part = publication_date or UNDATED
    identity = f"{source_url}\n{title}\n{date_part}"
    return f"{source_id}-{date_part}-{short_hash(identity, DOC_ID_HASH_LENGTH)}"


def build_document(source: SourceSpec, spec: DocumentSpec, extracted: ExtractedDocument) -> dict:
    navigation_lines = {line.casefold() for line in NAVIGATION_LINES.get(source.source_id, ())}
    start_marker = spec.start_marker or source.start_marker
    blocks = clean_blocks(extracted.blocks, navigation_lines, start_marker, source.stop_marker)
    text, block_spans = assemble(blocks)
    return {
        "doc_id": doc_id(source.source_id, spec.url, extracted.title, extracted.publication_date),
        "source_id": source.source_id,
        "title": extracted.title,
        "organization": source.organization,
        "publication_date": extracted.publication_date,
        "source_url": spec.url,
        "source_file": spec.file,
        "retrieved_at": file_date(spec.raw_path),
        "content_license": source.content_license,
        "themes": list(spec.themes or source.themes),
        "text": text,
        "blocks": block_spans,
        "image_urls": list(extracted.image_urls),
        "kind": extracted.kind or spec.kind,
        "duplicate_of": None,
        "near_duplicate_group": None,
    }


def parse_source(source: SourceSpec) -> list[dict]:
    documents = []
    for spec in source.documents:
        if not spec.raw_path.is_file():
            print(f"[FALTA] {spec.file}: correr primeiro scripts/corpus/fetch_corpus.py")
            continue
        for extracted in PARSERS[source.parser].parse(source, spec):
            documents.append(build_document(source, spec, extracted))
    return documents


# --- Duplicados -----------------------------------------------------------------------------

# Jaccard = |A ∩ B| / |A ∪ B| sobre os conjuntos de palavras; todos os pares de uma vez (A·Aᵀ dá as interseções).
WORD_PATTERN = r"(?u)\b\w+\b"


def jaccard_matrix(texts: list[str]) -> np.ndarray:
    """Matriz n×n de semelhança de Jaccard entre os conjuntos de palavras dos textos."""
    vectorizer = CountVectorizer(binary=True, lowercase=True, token_pattern=WORD_PATTERN)
    matrix = vectorizer.fit_transform(texts)
    intersections = (matrix @ matrix.T).toarray().astype(float)
    set_sizes = np.asarray(matrix.sum(axis=1)).ravel().astype(float)
    unions = set_sizes[:, None] + set_sizes[None, :] - intersections
    with np.errstate(divide="ignore", invalid="ignore"):
        similarities = np.where(unions > 0, intersections / unions, 0.0)
    return similarities


def _newest_first(documents: list[dict]) -> list[int]:
    def recency(index: int) -> tuple[str, str]:
        return (documents[index]["publication_date"] or UNDATED, documents[index]["doc_id"])

    return sorted(range(len(documents)), key=recency, reverse=True)


def mark_duplicates(documents: list[dict], threshold: float, grouped_sources: set[str]) -> None:
    """Sinaliza (sem remover) cópias exatas e reformulações; o representante é o mais recente.

    Cópia exata = texto igual ao de um documento mais recente (qualquer fonte). Reformulação =
    Jaccard ≥ limiar com um representante já escolhido da mesma fonte (não em cadeia: A≈B e
    B≈C não junta A e C se estes já pouco se parecem).
    """
    similarities = jaccard_matrix([document["text"] for document in documents])
    first_doc_id_by_text: dict[str, str] = {}
    representatives: list[int] = []
    for index in _newest_first(documents):
        document = documents[index]
        original_id = first_doc_id_by_text.setdefault(document["text"], document["doc_id"])
        if original_id != document["doc_id"]:
            document["duplicate_of"] = original_id
        same_source = [other for other in representatives if documents[other]["source_id"] == document["source_id"]]
        similar = [other for other in same_source if similarities[index, other] >= threshold]
        if similar and document["source_id"] in grouped_sources:
            best = max(similar, key=lambda other: similarities[index, other])
            documents[best]["near_duplicate_group"] = documents[best]["doc_id"]
            document["near_duplicate_group"] = documents[best]["doc_id"]
        elif document["duplicate_of"] is None:
            representatives.append(index)


def validate_documents(documents: list[dict]) -> list[str]:
    errors = []
    seen_ids = set()
    for document in documents:
        identifier = document["doc_id"]
        if identifier in seen_ids:
            errors.append(f"{identifier}: doc_id repetido")
        seen_ids.add(identifier)
        if not document["text"].strip():
            errors.append(f"{identifier}: documento vazio")
        for kind, start, end, _page in document["blocks"]:
            if not 0 <= start < end <= len(document["text"]):
                errors.append(f"{identifier}: bloco {kind} fora do texto [{start}, {end})")
    return errors


def build_documents(sources: list[SourceSpec]) -> list[dict]:
    documents = []
    for source in sources:
        documents.extend(parse_source(source))
    documents.sort(key=lambda document: (document["source_id"], document["publication_date"] or UNDATED, document["title"]))
    grouped_sources = {source.source_id for source in sources if source.remove_near_duplicates}
    mark_duplicates(documents, config.NEAR_DUPLICATE_SIMILARITY, grouped_sources)
    return documents


def main() -> list[dict]:
    documents = build_documents(load_sources())
    write_jsonl(documents, config.CORPUS_DOCUMENTS_PATH)
    copies = sum(1 for document in documents if document["duplicate_of"])
    grouped = sum(1 for document in documents if document["near_duplicate_group"])
    print(f"Documentos: {len(documents)} · cópias exatas: {copies} · em grupos de reformulações: {grouped}")
    print(f"Guardado em {config.CORPUS_DOCUMENTS_PATH}")
    return documents


if __name__ == "__main__":
    main()
