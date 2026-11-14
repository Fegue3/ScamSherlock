"""HTML/PDF → blocos (título, parágrafo, item de lista) → limpeza → texto final com posições.

1. Extração: cada bloco guarda o tipo e, nos PDF, a página. Seletores aninhados não duplicam
   texto; cabeçalhos/rodapés repetidos e números de página dos PDF são descartados.
2. Limpeza conservadora: espaços, invisíveis, blocos vazios/repetidos e linhas de navegação
   conhecidas. Acentos, pontuação, aspas «» e URLs ficam como estão.
3. Montagem: linha em branco entre parágrafos, quebra simples entre itens de lista, e a posição
   [início, fim) de cada bloco no texto final (o chunking corta por aí e sabe a página).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

HEADING = "heading"
PARAGRAPH = "paragraph"
LIST_ITEM = "list_item"

LIST_ITEM_PREFIX = "- "
PARAGRAPH_SEPARATOR = "\n\n"
LIST_ITEM_SEPARATOR = "\n"


@dataclass(frozen=True)
class TextBlock:
    kind: str
    text: str
    page: int | None = None


# --- HTML -----------------------------------------------------------------------------------

HTML_PARSER = "html.parser"
HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCK_TAGS = {
    "p", "div", "section", "article", "ul", "ol", "table", "tr", "td", "th", "blockquote",
    "figure", "figcaption", "header", "footer", "dl", "dt", "dd", "main", "aside", "pre",
}
# Elementos sem texto útil (código, botões, ícones, formulários, menus).
REMOVED_TAGS = {"script", "style", "noscript", "button", "svg", "nav", "form", "iframe", "template", "select"}
SOURCE_WHITESPACE = re.compile(r"\s+")


def read_html(path: Path) -> BeautifulSoup:
    html = path.read_text(encoding="utf-8", errors="ignore")
    return BeautifulSoup(html, HTML_PARSER)


class _HtmlBlockCollector:
    """Percorre a árvore HTML e fecha um bloco sempre que entra/sai de um elemento de bloco."""

    def __init__(self):
        self.blocks: list[TextBlock] = []
        self._kind = PARAGRAPH
        self._pieces: list[str] = []

    def flush(self) -> None:
        text = "".join(self._pieces)
        if text.strip():
            self.blocks.append(TextBlock(self._kind, text))
        self._pieces = []
        self._kind = PARAGRAPH

    def visit(self, node) -> None:
        if isinstance(node, Comment):
            return
        if isinstance(node, NavigableString):
            self._pieces.append(SOURCE_WHITESPACE.sub(" ", str(node)))
            return
        if not isinstance(node, Tag) or node.name in REMOVED_TAGS:
            return
        if node.name == "br":
            self._pieces.append("\n")
        elif node.name in HEADING_TAGS:
            self._visit_block(node, HEADING)
        elif node.name == "li":
            self._visit_block(node, LIST_ITEM)
        elif node.name in BLOCK_TAGS:
            self._visit_block(node, PARAGRAPH)
        else:
            self._visit_children(node)

    def _visit_block(self, node: Tag, kind: str) -> None:
        self.flush()
        self._kind = kind
        self._visit_children(node)
        self.flush()

    def _visit_children(self, node: Tag) -> None:
        for child in node.children:
            self.visit(child)


def drop_nested_elements(elements: list[Tag]) -> list[Tag]:
    """Só os elementos de topo: o seletor CSS apanha pais e filhos e duplicaria o texto."""
    element_ids = {id(element) for element in elements}
    top_level = []
    for element in elements:
        ancestor_ids = {id(parent) for parent in element.parents}
        if not ancestor_ids & element_ids:
            top_level.append(element)
    return top_level


def html_to_blocks(elements: list[Tag]) -> list[TextBlock]:
    collector = _HtmlBlockCollector()
    for element in drop_nested_elements(elements):
        collector.visit(element)
        collector.flush()
    return collector.blocks


# --- PDF ------------------------------------------------------------------------------------

PDF_TEXT_BLOCK = 0
PDF_MARGIN_RATIO = 0.12          # cabeçalhos/rodapés vivem nos 12% de cima/baixo/lados da página
BLANK_LINE_MODE_MIN_RATIO = 0.05 # ≥5% de linhas vazias: são as linhas vazias que separam parágrafos
HORIZONTAL_DIRECTION = (1.0, 0.0)
LINE_DIGITS = re.compile(r"\d+")
PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,3}\s*$")
NUMBERED_START = re.compile(r"^\s*(?:\d{1,2}[.)]|[a-z][.)])\s")
BULLET_START = re.compile(r"^\s*(?:[•●▪◦‣∙·]\s*|[-–]\s+)")
SENTENCE_END = re.compile(r"[.!?:;»\"”)]\s*$")
HYPHENATED_LINE_END = re.compile(r"[A-Za-zÀ-ÿ]-$")
LEADING_WORD = re.compile(r"^([a-zà-ÿ]+)")
# Antes de um pronome átono o verbo acaba em vogal, r, s, z ou m («fazê-lo», «pedindo-lhe»);
# um fragmento acabado noutra consoante («regularmen-te», «urgên-cia») é uma palavra partida.
WORD_BREAK_ENDING = re.compile(r"[bcdfghjklnpqtvwxy]$", re.IGNORECASE)
CLITIC_PRONOUNS = {
    "me", "te", "se", "nos", "vos", "lhe", "lhes", "o", "a", "os", "as", "lo", "la", "los", "las",
    "no", "na", "nas", "mo", "ma", "mos", "mas", "to", "ta", "lho", "lha", "lhos", "lhas",
}


@dataclass(frozen=True)
class PdfLine:
    text: str
    page: int
    in_margin: bool
    block_number: int
    block_line_count: int


def _is_margin_line(line: dict, page_width: float, page_height: float) -> bool:
    """Linha nas faixas de cima/baixo/lados da página, ou rodada (títulos correntes verticais)."""
    x_left, y_top, x_right, y_bottom = line["bbox"]
    if tuple(line["dir"]) != HORIZONTAL_DIRECTION:
        return True
    in_top_or_bottom = y_bottom <= page_height * PDF_MARGIN_RATIO or y_top >= page_height * (1 - PDF_MARGIN_RATIO)
    in_sides = x_right <= page_width * PDF_MARGIN_RATIO or x_left >= page_width * (1 - PDF_MARGIN_RATIO)
    return in_top_or_bottom or in_sides


def _page_lines(page, page_number: int) -> list[PdfLine]:
    lines = []
    for block_number, block in enumerate(page.get_text("dict")["blocks"]):
        if block.get("type") != PDF_TEXT_BLOCK:
            continue
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            in_margin = _is_margin_line(line, page.rect.width, page.rect.height)
            lines.append(PdfLine(text, page_number, in_margin, block_number, len(block["lines"])))
    return lines


def _margin_key(line_text: str) -> str:
    """Linha sem dígitos: «Página 2» e «Página 3» são a mesma linha de rodapé."""
    without_digits = LINE_DIGITS.sub("", line_text)
    return without_digits.strip().casefold()


def repeated_margin_keys(lines: list[PdfLine], page_count: int, page_ratio: float, min_pages: int) -> set[str]:
    if page_count < min_pages:
        return set()
    pages_by_key: dict[str, set[int]] = {}
    for line in lines:
        key = _margin_key(line.text)
        if line.in_margin and key:
            pages_by_key.setdefault(key, set()).add(line.page)
    minimum_pages = max(min_pages, round(page_count * page_ratio))
    repeated = {key for key, pages in pages_by_key.items() if len(pages) >= minimum_pages}
    return repeated


def join_lines(previous: str, following: str) -> str:
    """Junta duas linhas do mesmo parágrafo, desfazendo a translineação («urgên-» + «cia»)."""
    previous = previous.rstrip()
    following = following.lstrip()
    if not HYPHENATED_LINE_END.search(previous):
        return f"{previous} {following}"
    word_match = LEADING_WORD.match(following)
    is_verb_with_pronoun = (
        word_match is not None
        and word_match.group(1) in CLITIC_PRONOUNS
        and not WORD_BREAK_ENDING.search(previous[:-1])
    )
    if word_match is None or is_verb_with_pronoun:
        return f"{previous}{following}"
    return f"{previous[:-1]}{following}"


def _starts_new_paragraph(line_text: str) -> bool:
    return bool(NUMBERED_START.match(line_text) or BULLET_START.match(line_text))


class _PdfParagraphBuilder:
    """Agrupa linhas em parágrafos.

    PDF gerados a partir de Word (os do MP) separam parágrafos com linhas vazias e partem texto
    justificado palavra a palavra; nesses («modo linha vazia») só as linhas vazias contam. Nos
    outros, um bloco PDF com várias linhas é um parágrafo. Numeração e marcadores abrem sempre
    parágrafo novo. Um parágrafo continua na página seguinte se a frase não tiver acabado.
    """

    def __init__(self, blank_line_mode: bool):
        self.blocks: list[TextBlock] = []
        self._blank_line_mode = blank_line_mode
        self._text = ""
        self._kind = PARAGRAPH
        self._page: int | None = None
        self._last_line: PdfLine | None = None
        self._pending_break = False

    def flush(self) -> None:
        if self._text.strip():
            self.blocks.append(TextBlock(self._kind, self._text.strip(), self._page))
        self._text = ""
        self._kind = PARAGRAPH

    def add(self, line: PdfLine) -> None:
        if not line.text.strip():
            self._pending_break = True
            return
        if self._text and not self._continues_on_next_page(line):
            if self._pending_break or self._starts_new_paragraph_on_same_page(line):
                self.flush()
        self._pending_break = False
        if self._text:
            self._text = join_lines(self._text, line.text)
        else:
            self._start(line)
        self._last_line = line

    def _start(self, line: PdfLine) -> None:
        text = line.text
        if BULLET_START.match(text):
            self._kind = LIST_ITEM
            text = BULLET_START.sub("", text)
        self._text = text.strip()
        self._page = line.page

    def _continues_on_next_page(self, line: PdfLine) -> bool:
        if line.page == self._last_line.page:
            return False
        sentence_is_open = not SENTENCE_END.search(self._text)
        looks_like_continuation = line.text.lstrip()[:1].islower() or self._text.rstrip().endswith(",")
        return sentence_is_open and looks_like_continuation and not _starts_new_paragraph(line.text)

    def _starts_new_paragraph_on_same_page(self, line: PdfLine) -> bool:
        previous = self._last_line
        if line.page != previous.page or _starts_new_paragraph(line.text):
            return True
        if self._blank_line_mode or line.block_number == previous.block_number:
            return False
        both_single_line_blocks = line.block_line_count == 1 and previous.block_line_count == 1
        return not both_single_line_blocks


def _uses_blank_lines_between_paragraphs(lines: list[PdfLine]) -> bool:
    if not lines:
        return False
    blank_count = sum(1 for line in lines if not line.text.strip())
    blank_ratio = blank_count / len(lines)
    return blank_ratio >= BLANK_LINE_MODE_MIN_RATIO


def pdf_to_blocks(pdf, page_ratio: float, min_pages: int) -> list[TextBlock]:
    """Blocos de um `pymupdf.Document`, sem cabeçalhos/rodapés repetidos nem números de página."""
    lines: list[PdfLine] = []
    for page_index, page in enumerate(pdf):
        lines.extend(_page_lines(page, page_index + 1))
    repeated_keys = repeated_margin_keys(lines, pdf.page_count, page_ratio, min_pages)
    builder = _PdfParagraphBuilder(_uses_blank_lines_between_paragraphs(lines))
    for line in lines:
        is_header_or_footer = line.in_margin and _margin_key(line.text) in repeated_keys
        if is_header_or_footer or PAGE_NUMBER_LINE.match(line.text):
            continue
        builder.add(line)
    builder.flush()
    return builder.blocks


# --- Limpeza ----------------------------------------------------------------------------------

# Invisíveis (zero-width, BOM), hífen suave e ícones de fontes (Área de Uso Privado).
INVISIBLE_CHARACTERS = re.compile(r"[​‌‍⁠﻿­-]")
# Espaços tipográficos (não separável, fino, «en/em space») → espaço normal.
SPECIAL_SPACES = re.compile(r"[  -   　]")
SPACES = re.compile(r"[ \t]+")
SPACE_BEFORE_PUNCTUATION = re.compile(r" +([.,;:!?)\]»])(?=\s|$)")
SPACE_AFTER_OPENING = re.compile(r"([(\[«]) +")
WORD = re.compile(r"\w+")


def normalize_text(text: str) -> str:
    """NFC, sem invisíveis, espaços únicos por linha, sem linhas vazias nem espaço antes de pontuação."""
    composed = unicodedata.normalize("NFC", text)
    visible = INVISIBLE_CHARACTERS.sub("", composed)
    plain_spaces = SPECIAL_SPACES.sub(" ", visible)
    lines = [SPACES.sub(" ", line).strip() for line in plain_spaces.split("\n")]
    joined = "\n".join(line for line in lines if line)
    without_space_before = SPACE_BEFORE_PUNCTUATION.sub(r"\1", joined)
    return SPACE_AFTER_OPENING.sub(r"\1", without_space_before)


def _without_noise(blocks: list[TextBlock], navigation_lines: set[str]) -> list[TextBlock]:
    """Sem blocos vazios, só de pontuação, de navegação, ou repetidos (fica o primeiro)."""
    seen_texts: set[str] = set()
    kept = []
    for block in blocks:
        key = block.text.casefold()
        is_noise = not WORD.search(key) or key in navigation_lines or key in seen_texts
        if not is_noise:
            seen_texts.add(key)
            kept.append(block)
    return kept


def _from_marker(blocks: list[TextBlock], marker: str | None) -> list[TextBlock]:
    """Descarta o texto antes da primeira ocorrência de `marker` (p. ex. cabeçalho do site)."""
    for index, block in enumerate(blocks):
        position = block.text.find(marker) if marker else -1
        if position >= 0:
            return [replace(block, text=block.text[position:]), *blocks[index + 1:]]
    return blocks


def _until_marker(blocks: list[TextBlock], marker: str | None) -> list[TextBlock]:
    """Descarta o texto a partir da primeira ocorrência de `marker` (p. ex. rodapé legal)."""
    for index, block in enumerate(blocks):
        position = block.text.find(marker) if marker else -1
        if position < 0:
            continue
        kept = list(blocks[:index])
        remaining = block.text[:position].strip()
        if remaining:
            kept.append(replace(block, text=remaining))
        return kept
    return blocks


def clean_blocks(blocks: list[TextBlock], navigation_lines: set[str],
                 start_marker: str | None, stop_marker: str | None) -> list[TextBlock]:
    normalized = [replace(block, text=normalize_text(block.text)) for block in blocks]
    without_noise = _without_noise(normalized, navigation_lines)
    from_start = _from_marker(without_noise, start_marker)
    cleaned = _until_marker(from_start, stop_marker)
    while cleaned and cleaned[-1].kind == HEADING:   # título sem conteúdo depois = resto de navegação
        cleaned.pop()
    return cleaned


# --- Montagem ---------------------------------------------------------------------------------

def assemble(blocks: list[TextBlock]) -> tuple[str, list[list]]:
    """Texto final e `[tipo, início, fim, página]` de cada bloco nesse texto."""
    pieces: list[str] = []
    spans: list[list] = []
    position = 0
    previous_kind = None
    for block in blocks:
        if previous_kind is not None:
            both_list_items = previous_kind == LIST_ITEM and block.kind == LIST_ITEM
            separator = LIST_ITEM_SEPARATOR if both_list_items else PARAGRAPH_SEPARATOR
            pieces.append(separator)
            position += len(separator)
        rendered = LIST_ITEM_PREFIX + block.text if block.kind == LIST_ITEM else block.text
        pieces.append(rendered)
        spans.append([block.kind, position, position + len(rendered), block.page])
        position += len(rendered)
        previous_kind = block.kind
    return "".join(pieces), spans
