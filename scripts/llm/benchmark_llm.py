"""Benchmark local dos LLM candidatos (PRD §5: escolher o modelo após benchmark).

Corre o sistema completo (RAG + LLM) com cada modelo instalado e mede o tempo, se o veredicto
é o esperado, os avisos da verificação (JSON estragado, citações inventadas) e as marcas típicas
de português do Brasil na resposta.

Uso:
    python3 -m scripts.llm.benchmark_llm
"""

import re
import time
from dataclasses import dataclass

import config
from core.analysis import Analysis, SmsAnalyser
from core.llm_local import LlamaCppGenerator
from rag.search import ChunkSearcher

# (SMS, veredicto esperado): escritas à mão, fora das SMS de teste da avaliação.
BENCHMARK_SMS = [
    ("A sua encomenda está retida. Pague 1,99€ para libertar: [LINK_REMOVIDO]", "fraudulent"),
    ("O seu banco: detetámos um acesso suspeito. Confirme os seus dados em [LINK_REMOVIDO] ou a conta será "
     "bloqueada hoje.", "fraudulent"),
    ("O seu código de verificação MB WAY é 482913. Não partilhe este código com ninguém.", "legitimate"),
]

# Heurística simples: formas frequentes no pt-BR e raras no pt-PT.
BRAZILIAN_PORTUGUESE_WORDS = [
    "você", "celular", "liberar", "registrar", "usuário", "tela", "equipe",
    "contato", "contatar", "eletrônico", "senhor",
]
# "está pedindo" (pt-BR) em vez de "está a pedir" (pt-PT).
PROGRESSIVE_GERUND_PATTERN = re.compile(r"\b(?:estou|está|estão|estamos|esteja)\s+\w+(?:ando|endo|indo)\b")


@dataclass(frozen=True)
class BenchmarkResult:
    model_name: str
    sms: str
    expected_verdict: str
    analysis: Analysis
    elapsed_seconds: float
    brazilian_markers: list[str]


def find_brazilian_markers(text: str) -> list[str]:
    lowercase_text = text.lower()
    words_in_text = set(re.findall(r"\w+", lowercase_text))
    markers_found = []
    for word in BRAZILIAN_PORTUGUESE_WORDS:
        if word in words_in_text:
            markers_found.append(word)
    gerund_matches = PROGRESSIVE_GERUND_PATTERN.findall(lowercase_text)
    markers_found.extend(gerund_matches)
    return markers_found


def run_single_benchmark(model_name: str, analyser: SmsAnalyser, sms: str, expected_verdict: str) -> BenchmarkResult:
    start_time = time.perf_counter()
    analysis = analyser.analyse(sms)
    elapsed_seconds = time.perf_counter() - start_time
    answer_text = f"{analysis.explanation} {analysis.recommendation}"
    return BenchmarkResult(
        model_name=model_name,
        sms=sms,
        expected_verdict=expected_verdict,
        analysis=analysis,
        elapsed_seconds=elapsed_seconds,
        brazilian_markers=find_brazilian_markers(answer_text),
    )


def print_result(result: BenchmarkResult) -> None:
    analysis = result.analysis
    outcome = "certo" if analysis.verdict == result.expected_verdict else f"ERRADO (esperado {result.expected_verdict})"
    print(f"\n=== {result.model_name} | {result.elapsed_seconds:.1f}s | {analysis.verdict}: {outcome}")
    print(f"SMS: {result.sms}")
    print(f"Marcas pt-BR: {result.brazilian_markers or 'nenhuma'} | Avisos: {analysis.warnings or 'nenhum'}")
    print(f"{analysis.explanation}\nRecomendação: {analysis.recommendation}")


def benchmark_model(model_name: str, spec: config.LLMModelSpec, searcher: ChunkSearcher) -> None:
    if not spec.path.is_file():
        print(f"\n[salto] {model_name} não está instalado ({spec.path})")
        return

    analyser = SmsAnalyser(LlamaCppGenerator(model_path=spec.path), searcher)
    for sms, expected_verdict in BENCHMARK_SMS:
        print_result(run_single_benchmark(model_name, analyser, sms, expected_verdict))


def main() -> None:
    print(f"Camadas na GPU: {config.LLM_GPU_LAYERS} (-1 = todas)")
    searcher = ChunkSearcher.from_disk()
    for model_name, spec in config.LLM_MODELS.items():
        if model_name == config.ARENA_ATTACKER_LLM_NAME:   # escreve burlas na arena; não é um candidato a detetor
            continue
        benchmark_model(model_name, spec, searcher)


if __name__ == "__main__":
    main()
