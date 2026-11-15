"""Leitura do manifesto de fontes do corpus (`data/sources_manifest.json`).

O manifesto é a lista curada do que entra no corpus: de onde vem cada documento,
como se chama o ficheiro descarregado e que metadados tem. É partilhado pela recolha
(`scripts/corpus/fetch_corpus.py`) e pela ingestão (`rag/ingest.py`).

Regra: o que vale para todo o site fica na fonte (`SourceSpec`); o que é próprio de uma
página fica no documento (`DocumentSpec`), que pode substituir os temas da fonte.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import config

# Tipo de documento: alerta sobre uma campanha concreta, ou conselho geral (como reconhecer
# comunicações verdadeiras e falsas). A pesquisa garante sempre um conselho entre os excertos.
ALERT = "alert"
ADVICE = "advice"


@dataclass(frozen=True)
class DocumentSpec:
    """Um ficheiro a descarregar. Título e data são opcionais quando o parser os extrai."""

    url: str
    file: str
    title: str | None = None
    publication_date: str | None = None
    themes: tuple[str, ...] | None = None  # substitui os temas da fonte
    start_marker: str | None = None        # substitui o marcador de início da fonte
    kind: str = ALERT                      # ALERT ou ADVICE

    @property
    def raw_path(self) -> Path:
        return config.CORPUS_RAW_DIR / self.file


@dataclass(frozen=True)
class SourceSpec:
    """Uma entidade (CTT, AT, …) e a forma de extrair texto dos seus ficheiros."""

    source_id: str
    organization: str
    parser: str
    themes: tuple[str, ...]
    content_license: str
    documents: tuple[DocumentSpec, ...]
    content_selector: str | None = None
    start_marker: str | None = None       # o texto útil começa aqui (cabeçalho comum ao site)
    stop_marker: str | None = None        # o texto útil acaba aqui (rodapé comum ao site)
    remove_near_duplicates: bool = False  # para fontes com muitos alertas do mesmo modelo (CTT)


def optional_tuple(values: list[str] | None) -> tuple[str, ...] | None:
    if values is None:
        return None
    return tuple(values)


def build_document_spec(document_data: dict) -> DocumentSpec:
    return DocumentSpec(
        url=document_data["url"],
        file=document_data["file"],
        title=document_data.get("title"),
        publication_date=document_data.get("publication_date"),
        themes=optional_tuple(document_data.get("themes")),
        start_marker=document_data.get("start_marker"),
        kind=document_data.get("kind", ALERT),
    )


def build_source_spec(source_data: dict) -> SourceSpec:
    documents = tuple(build_document_spec(document) for document in source_data["documents"])
    return SourceSpec(
        source_id=source_data["source_id"],
        organization=source_data["organization"],
        parser=source_data["parser"],
        themes=tuple(source_data["themes"]),
        content_license=source_data["content_license"],
        documents=documents,
        content_selector=source_data.get("content_selector"),
        start_marker=source_data.get("start_marker"),
        stop_marker=source_data.get("stop_marker"),
        remove_near_duplicates=source_data.get("remove_near_duplicates", False),
    )


def load_sources(manifest_path: Path = config.SOURCES_MANIFEST_PATH) -> list[SourceSpec]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = [build_source_spec(source) for source in manifest["sources"]]
    return sources
