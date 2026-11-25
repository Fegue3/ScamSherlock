"""Análise de uma SMS: pesquisa dos excertos (RAG) → prompt → LLM local → resposta verificada.

A resposta do LLM nunca é aceite às cegas: um veredicto fora dos três valores ou um JSON
estragado passa a «inconclusive», e citações de excertos que o LLM não recebeu são removidas.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

import config
from core.llm_local import LlamaCppGenerator, TextGenerator
from core.prompts import build_llm_only_messages, build_rag_messages
from rag.search import ChunkSearcher

VERDICTS = ("fraudulent", "legitimate", "inconclusive")
INCONCLUSIVE = "inconclusive"
# Passos que `SmsAnalyser.analyse` anuncia (a interface mostra-os enquanto a análise corre).
STEP_RETRIEVED = "retrieved"     # excertos encontrados; o LLM vai começar
STEP_GENERATED = "generated"     # o LLM respondeu; falta verificar a resposta


@dataclass
class Analysis:
    verdict: str
    explanation: str
    recommendation: str
    citations: list[str]                                  # chunk_id dos excertos que o LLM usou (já verificados)
    excerpts: list[dict]                                  # todos os excertos dados ao LLM, por ordem de relevância
    warnings: list[str] = field(default_factory=list)     # problemas encontrados na resposta do LLM


def validate_sms(sms_text: str) -> str:
    """SMS sem espaços nas pontas; recusa texto vazio ou demasiado longo para o contexto do LLM."""
    text = sms_text.strip()
    if not text:
        raise ValueError("A SMS está vazia.")
    if len(text) > config.SMS_MAX_CHARS:
        raise ValueError(f"A SMS tem {len(text)} caracteres; o máximo é {config.SMS_MAX_CHARS}.")
    return text


def parse_answer(raw_answer: str, excerpts: list[dict]) -> Analysis:
    """Lê o JSON do LLM e corrige o que não for de confiança, registando cada correção em `warnings`."""
    try:
        # O JSON vem do formato dos exemplos no prompt (forçá-lo com gramática é 4x mais lento); aceita ```json …```.
        answer = json.loads(raw_answer[raw_answer.find("{"):raw_answer.rfind("}") + 1])
    except json.JSONDecodeError:
        answer = None
    if not isinstance(answer, dict):
        return Analysis(INCONCLUSIVE, "", "", [], excerpts, ["O LLM não devolveu JSON válido."])

    warnings = []
    verdict = answer.get("verdict")
    if verdict not in VERDICTS:
        warnings.append(f"Veredicto inválido do LLM ({verdict!r}); passou a «{INCONCLUSIVE}».")
        verdict = INCONCLUSIVE

    # O LLM cita os excertos pelo número que tinham no prompt («1», 1 ou «[1]»), não pelo chunk_id.
    chunk_id_by_number = {str(number): excerpt["chunk_id"] for number, excerpt in enumerate(excerpts, start=1)}
    cited = answer.get("citations")
    cited_numbers = [str(item).strip("[] ") for item in cited] if isinstance(cited, list) else []
    citations = [chunk_id_by_number[number] for number in cited_numbers if number in chunk_id_by_number]
    invented = [number for number in cited_numbers if number not in chunk_id_by_number]
    if invented:
        warnings.append(f"Citações removidas (o LLM não recebeu estes excertos): {invented}")

    return Analysis(
        verdict=verdict,
        explanation=str(answer.get("explanation") or ""),
        recommendation=str(answer.get("recommendation") or ""),
        citations=list(dict.fromkeys(citations)),   # sem repetidos, pela ordem em que o LLM citou
        excerpts=excerpts,
        warnings=warnings,
    )


class SmsAnalyser:
    def __init__(self, generator: TextGenerator, searcher: ChunkSearcher):
        self._generator = generator
        self.searcher = searcher

    @property
    def generator(self) -> TextGenerator:
        return self._generator

    @classmethod
    def from_disk(cls) -> "SmsAnalyser":
        """O LLM local (já carregado na GPU, para a 1.ª análise não esperar por ele) e o índice dos chunks."""
        generator = LlamaCppGenerator()
        generator.load()
        return cls(generator, ChunkSearcher.from_disk())

    def analyse(self, sms_text: str, on_step: Callable[[str, list[dict]], None] | None = None) -> Analysis:
        """`on_step(passo, excertos)` é chamado depois de cada passo (STEP_*), para mostrar o progresso."""
        text = validate_sms(sms_text)
        excerpts = [chunk for chunk, _score in self.searcher.retrieve(text)]
        if on_step:
            on_step(STEP_RETRIEVED, excerpts)
        messages = build_rag_messages(text, excerpts)
        raw_answer = self._generator.generate(messages)
        if on_step:
            on_step(STEP_GENERATED, excerpts)
        analysis = parse_answer(raw_answer, excerpts)
        return analysis

    def analyse_without_sources(self, sms_text: str) -> Analysis:
        """O mesmo LLM sem RAG (só a SMS): a linha de base da avaliação, verificada da mesma forma."""
        text = validate_sms(sms_text)
        raw_answer = self._generator.generate(build_llm_only_messages(text))
        analysis = parse_answer(raw_answer, [])
        return analysis
