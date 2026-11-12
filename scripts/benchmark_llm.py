"""Benchmark local dos LLM candidatos (PRD §22: escolher o modelo após benchmark).

Para cada modelo instalado mede o tempo e a velocidade de geração e conta
marcas típicas de português do Brasil na resposta.

Uso:
    python3 scripts/benchmark_llm.py
"""

import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from core.llm_local import GenerationSettings, LlamaCppGenerator  # noqa: E402
from core.prompts import build_chat_messages  # noqa: E402

BENCHMARK_MAX_TOKENS = 300
BENCHMARK_TASK = (
    "Explica ao utilizador, em 3 a 4 frases, porque é que esta SMS pode ser fraudulenta "
    "e o que deve fazer."
)
BENCHMARK_SMS = [
    "A sua encomenda está retida. Pague 1,99€ para libertar: [LINK_REMOVIDO]",
    "O seu banco: detetámos um acesso suspeito. Confirme os seus dados em [LINK_REMOVIDO] ou a conta será bloqueada hoje.",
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
    answer: str
    elapsed_seconds: float
    tokens_per_second: float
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


def count_tokens(generator: LlamaCppGenerator, text: str) -> int:
    tokens = generator.tokenize(text)
    return len(tokens)


def run_single_benchmark(model_name: str, generator: LlamaCppGenerator, sms: str) -> BenchmarkResult:
    messages = build_chat_messages(BENCHMARK_TASK, sms)
    settings = GenerationSettings(max_tokens=BENCHMARK_MAX_TOKENS)

    start_time = time.perf_counter()
    answer = generator.generate(messages, settings)
    elapsed_seconds = time.perf_counter() - start_time

    generated_tokens = count_tokens(generator, answer)
    tokens_per_second = generated_tokens / elapsed_seconds
    return BenchmarkResult(
        model_name=model_name,
        sms=sms,
        answer=answer,
        elapsed_seconds=elapsed_seconds,
        tokens_per_second=tokens_per_second,
        brazilian_markers=find_brazilian_markers(answer),
    )


def print_result(result: BenchmarkResult) -> None:
    print(f"\n=== {result.model_name} | {result.elapsed_seconds:.1f}s | {result.tokens_per_second:.1f} tok/s")
    print(f"SMS: {result.sms}")
    print(f"Marcas pt-BR: {result.brazilian_markers or 'nenhuma'}")
    print(result.answer)


def benchmark_model(model_name: str, spec: config.LLMModelSpec) -> None:
    if not spec.path.is_file():
        print(f"\n[salto] {model_name} não está instalado ({spec.path})")
        return

    generator = LlamaCppGenerator(model_path=spec.path)
    for sms in BENCHMARK_SMS:
        result = run_single_benchmark(model_name, generator, sms)
        print_result(result)


def main() -> None:
    print(f"Camadas na GPU: {config.LLM_GPU_LAYERS} (-1 = todas)")
    for model_name, spec in config.LLM_MODELS.items():
        benchmark_model(model_name, spec)


if __name__ == "__main__":
    main()
