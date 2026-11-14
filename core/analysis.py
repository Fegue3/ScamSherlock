"""Análise de uma SMS: pesquisa dos excertos (RAG) → prompt → LLM local → resposta verificada.

A resposta do LLM nunca é aceite às cegas: um veredicto fora dos três valores ou um JSON
estragado passa a «inconclusive», e citações de excertos que o LLM não recebeu são removidas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import config
from core.llm_local import GenerationSettings, LlamaCppGenerator, TextGenerator
from core.prompts import build_rag_messages
from rag.search import ChunkSearcher

VERDICTS = ("fraudulent", "legitimate", "inconclusive")
INCONCLUSIVE = "inconclusive"


@dataclass
class Analysis:
    verdict: str
    explanation: str
    recommendation: str
    citations: list[str]                                  # IDs dos excertos que o LLM usou (já verificados)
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

    given_ids = {excerpt["chunk_id"] for excerpt in excerpts}
    cited = answer.get("citations")
    cited = [chunk_id for chunk_id in cited if isinstance(chunk_id, str)] if isinstance(cited, list) else []
    citations = [chunk_id for chunk_id in cited if chunk_id in given_ids]
    invented = [chunk_id for chunk_id in cited if chunk_id not in given_ids]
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
        self._searcher = searcher

    @classmethod
    def from_disk(cls) -> "SmsAnalyser":
        """O LLM local e o índice dos chunks guardados em disco (o modelo só carrega na 1.ª análise)."""
        return cls(LlamaCppGenerator(), ChunkSearcher.from_disk())

    def analyse(self, sms_text: str) -> Analysis:
        text = validate_sms(sms_text)
        excerpts = [chunk for chunk, _score in self._searcher.retrieve(text)]
        messages = build_rag_messages(text, excerpts)
        raw_answer = self._generator.generate(messages, GenerationSettings())
        analysis = parse_answer(raw_answer, excerpts)
        return analysis
