"""`documents.jsonl` → `chunks.jsonl`: os excertos que o RAG pesquisa e o LLM cita.

Cada chunk é uma fatia exata do texto do documento: `chunk.text == doc.text[start:end]`.
Assim qualquer citação aponta para o documento e para a posição de onde veio.

Algoritmo:
1. Unidades = blocos do documento (parágrafos, itens, títulos). Um bloco maior do que o
   máximo é dividido em frases; uma frase maior do que o máximo, em palavras.
2. Juntam-se unidades seguidas até ao tamanho-alvo, sem passar o máximo.
3. Um título nunca fica no fim de um chunk: passa para o seguinte, com o texto a que pertence.
4. Sobreposição: o chunk seguinte recomeça nas últimas unidades do anterior que caibam em
   `overlap_chars` (frases/parágrafos inteiros, nunca palavras cortadas).
5. Um resto pequeno (< mínimo) junta-se ao chunk anterior se couber no máximo.

Cópias exatas de outro documento (`duplicate_of`) não geram chunks.

Uso:
    python3 -m rag.chunking
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import config
from core.io_utils import read_jsonl, write_jsonl
from rag.extraction import HEADING

CHUNK_NUMBER_DIGITS = 3
SENTENCE_END_CANDIDATE = re.compile(r"[.!?…][\"»”)]*\s+")
SENTENCE_START = re.compile(r"[A-ZÀ-Ý0-9«\"“(\-]")
ABBREVIATION_BEFORE_PERIOD = re.compile(r"(?:\b(?:av|dr|dra|sr|sra|n\.?º|n\.?o|p\.\s?ex|art|etc|ex|nº|tel|pág)\.)$",
                                        re.IGNORECASE)


@dataclass(frozen=True)
class ChunkingParameters:
    target_chars: int
    max_chars: int
    overlap_chars: int
    min_chars: int

    @classmethod
    def from_config(cls) -> "ChunkingParameters":
        """Parâmetros com os valores CHUNK_* do config.py."""
        return cls(config.CHUNK_TARGET_CHARS, config.CHUNK_MAX_CHARS, config.CHUNK_OVERLAP_CHARS, config.CHUNK_MIN_CHARS)


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    is_heading: bool = False

    @property
    def length(self) -> int:
        """Número de caracteres da unidade."""
        return self.end - self.start


# --- Unidades -------------------------------------------------------------------------------

def sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Divide text[start:end] em frases (fim em . ! ? … seguido de maiúscula/número)."""
    spans = []
    sentence_start = start
    segment = text[start:end]
    for match in SENTENCE_END_CANDIDATE.finditer(segment):
        boundary = start + match.end()
        before_period = text[sentence_start:start + match.start() + 1]
        next_character = text[boundary:boundary + 1]
        if ABBREVIATION_BEFORE_PERIOD.search(before_period) or not SENTENCE_START.match(next_character):
            continue
        sentence_end = start + match.start() + 1
        spans.append((sentence_start, sentence_end))
        sentence_start = boundary
    if sentence_start < end:
        spans.append((sentence_start, end))
    return spans


def word_window_spans(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Último recurso para uma frase gigante: cortar em espaços, nunca a meio de uma palavra."""
    spans = []
    window_start = start
    while end - window_start > max_chars:
        cut = text.rfind(" ", window_start, window_start + max_chars)
        if cut <= window_start:
            cut = window_start + max_chars
        spans.append((window_start, cut))
        window_start = cut
        while window_start < end and text[window_start].isspace():
            window_start += 1
    if window_start < end:
        spans.append((window_start, end))
    return spans


def document_units(text: str, blocks: list[list], max_chars: int) -> list[Unit]:
    """Parte o documento em unidades (blocos; frases ou janelas de palavras se o bloco passar max_chars)."""
    units = []
    for kind, start, end, _page in blocks:
        if end - start <= max_chars:
            units.append(Unit(start, end, kind == HEADING))
            continue
        for sentence_start, sentence_end in sentence_spans(text, start, end):
            if sentence_end - sentence_start <= max_chars:
                units.append(Unit(sentence_start, sentence_end))
                continue
            for piece_start, piece_end in word_window_spans(text, sentence_start, sentence_end, max_chars):
                units.append(Unit(piece_start, piece_end))
    return units


# --- Empacotamento ----------------------------------------------------------------------------

def _span_length(units: list[Unit]) -> int:
    """Caracteres do início da primeira unidade ao fim da última."""
    return units[-1].end - units[0].start


def _overlap_units(chunk_units: list[Unit], overlap_chars: int) -> list[Unit]:
    """Últimas unidades do chunk que cabem na sobreposição (deixa sempre pelo menos uma nova)."""
    overlap: list[Unit] = []
    for unit in reversed(chunk_units[1:]):
        candidate = [unit, *overlap]
        if _span_length(candidate) > overlap_chars:
            break
        overlap = candidate
    return overlap


def _move_trailing_headings(chunk_units: list[Unit]) -> tuple[list[Unit], list[Unit]]:
    """Separa títulos no fim do chunk para abrirem o chunk seguinte."""
    kept = list(chunk_units)
    moved: list[Unit] = []
    while len(kept) > 1 and kept[-1].is_heading:
        moved.insert(0, kept.pop())
    return kept, moved


def pack_units(units: list[Unit], parameters: ChunkingParameters) -> list[list[Unit]]:
    """Junta frases/parágrafos em chunks até ~target_chars; cada chunk novo repete o fim do anterior."""
    chunks: list[list[Unit]] = []
    current: list[Unit] = []
    overlap_count = 0          # quantas unidades do início de `current` vêm do chunk anterior
    index = 0
    while index < len(units):
        unit = units[index]
        candidate = [*current, unit]
        fits_target = _span_length(candidate) <= parameters.target_chars
        current_too_small = bool(current) and _span_length(current) < parameters.min_chars
        fits_max = _span_length(candidate) <= parameters.max_chars
        if not current or fits_target or (current_too_small and fits_max):
            current = candidate
            index += 1
            continue
        if len(current) == overlap_count:
            # Só havia sobreposição e a unidade nova não cabe com ela: dispensa-se a sobreposição.
            current = []
            overlap_count = 0
            continue
        closed, moved_headings = _move_trailing_headings(current)
        chunks.append(closed)
        overlap = [] if moved_headings else _overlap_units(closed, parameters.overlap_chars)
        current = [*overlap, *moved_headings]
        overlap_count = len(overlap)
    if current and len(current) > overlap_count:
        chunks.append(current)
    return merge_small_tail(chunks, parameters)


def merge_small_tail(chunks: list[list[Unit]], parameters: ChunkingParameters) -> list[list[Unit]]:
    """Se o último chunk for mais pequeno que min_chars, junta-o ao anterior (sem passar max_chars)."""
    if len(chunks) < 2:
        return chunks
    tail = chunks[-1]
    previous = chunks[-2]
    if _span_length(tail) >= parameters.min_chars:
        return chunks
    merged_units = previous + [unit for unit in tail if unit.start >= previous[-1].end]
    if _span_length(merged_units) > parameters.max_chars:
        return chunks
    merged_chunks = [*chunks[:-2], merged_units]
    return merged_chunks


# --- Registos -------------------------------------------------------------------------------

def page_and_section(document: dict, position: int) -> tuple[int | None, str | None]:
    """Página do bloco onde `position` cai e o último título antes dele."""
    page = None
    section = None
    for kind, start, end, block_page in document["blocks"]:
        if start > position:
            break
        page = block_page
        if kind == HEADING:
            section = document["text"][start:end]
    return page, section


def build_chunk(document: dict, number: int, start: int, end: int) -> dict:
    """Registo do chunk: texto, posição, página, secção e metadados do documento."""
    page, section = page_and_section(document, start)
    return {
        "chunk_id": f"{document['doc_id']}-C{number:0{CHUNK_NUMBER_DIGITS}d}",
        "doc_id": document["doc_id"],
        "text": document["text"][start:end],
        "start_char": start,
        "end_char": end,
        "page": page,
        "section": section,
        "title": document["title"],
        "organization": document["organization"],
        "publication_date": document["publication_date"],
        "source_url": document["source_url"],
        "themes": document["themes"],
        "near_duplicate_group": document["near_duplicate_group"],
        "kind": document["kind"],
    }


def chunk_document(document: dict, parameters: ChunkingParameters) -> list[dict]:
    """Todos os chunks de um documento, numerados a partir de 1."""
    units = document_units(document["text"], document["blocks"], parameters.max_chars)
    if not units:
        return []
    chunks = []
    for number, chunk_units in enumerate(pack_units(units, parameters), start=1):
        chunks.append(build_chunk(document, number, chunk_units[0].start, chunk_units[-1].end))
    return chunks


def chunk_corpus(documents: list[dict], parameters: ChunkingParameters) -> list[dict]:
    """Chunks de todos os documentos, saltando os duplicados."""
    chunks = []
    for document in documents:
        if document["duplicate_of"] is None:
            chunks.extend(chunk_document(document, parameters))
    return chunks


# --- Validação ------------------------------------------------------------------------------

def validate_chunks(chunks: list[dict], documents: list[dict], parameters: ChunkingParameters) -> list[str]:
    """Cada chunk = fatia exata do documento, dentro do tamanho, ID único; nenhum texto fica de fora."""
    errors = []
    documents_by_id = {document["doc_id"]: document for document in documents}
    seen_ids = set()
    covered: dict[str, list[tuple[int, int]]] = {}
    for chunk in chunks:
        identifier = chunk["chunk_id"]
        if identifier in seen_ids:
            errors.append(f"{identifier}: chunk_id repetido")
        seen_ids.add(identifier)
        document = documents_by_id[chunk["doc_id"]]
        if document["text"][chunk["start_char"]:chunk["end_char"]] != chunk["text"]:
            errors.append(f"{identifier}: texto não corresponde a doc.text[start:end]")
        if len(chunk["text"]) > parameters.max_chars and " " in chunk["text"]:
            errors.append(f"{identifier}: {len(chunk['text'])} caracteres > máximo {parameters.max_chars}")
        covered.setdefault(chunk["doc_id"], []).append((chunk["start_char"], chunk["end_char"]))
    for identifier, spans in covered.items():
        uncovered = _uncovered_characters(documents_by_id[identifier]["text"], spans)
        if uncovered:
            errors.append(f"{identifier}: {uncovered} caracteres fora de qualquer chunk")
    return errors


def _uncovered_characters(text: str, spans: list[tuple[int, int]]) -> int:
    """Quantos caracteres (sem contar espaços) do texto não ficaram em nenhum chunk."""
    is_covered = [False] * len(text)
    for start, end in spans:
        is_covered[start:end] = [True] * (end - start)
    uncovered = [character for character, covered in zip(text, is_covered) if not covered and not character.isspace()]
    return len(uncovered)


def main() -> list[dict]:
    """Lê documents.jsonl, cria os chunks e grava chunks.jsonl."""
    parameters = ChunkingParameters.from_config()
    documents = read_jsonl(config.CORPUS_DOCUMENTS_PATH)
    chunks = chunk_corpus(documents, parameters)
    write_jsonl(chunks, config.CHUNKS_PATH)
    print(f"Chunks: {len(chunks)} · guardado em {config.CHUNKS_PATH}")
    return chunks


if __name__ == "__main__":
    main()
