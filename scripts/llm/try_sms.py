"""Analisar SMS no terminal com o sistema completo (RAG + LLM local), até haver interface.

Uso:
    python3 -m scripts.llm.try_sms                          # modo interativo
    python3 -m scripts.llm.try_sms "Texto da SMS aqui"      # uma única SMS
"""

import sys
import time

import config
from core.analysis import Analysis, SmsAnalyser

EXIT_COMMANDS = {"sair", "exit", "quit"}
PROMPT_SYMBOL = "\nSMS> "


def print_analysis(analysis: Analysis, elapsed_seconds: float) -> None:
    print(f"\nVeredicto: {analysis.verdict}\n\n{analysis.explanation}\n\nRecomendação: {analysis.recommendation}")
    excerpts_by_id = {excerpt["chunk_id"]: excerpt for excerpt in analysis.excerpts}
    for chunk_id in analysis.citations:
        excerpt = excerpts_by_id[chunk_id]
        print(f"  [{chunk_id}] {excerpt['organization']} · {excerpt['title']} · {excerpt['source_url']}")
    for warning in analysis.warnings:
        print(f"  Aviso: {warning}")
    print(f"[{config.LLM_NAME} | {len(analysis.excerpts)} excertos | {elapsed_seconds:.1f}s]")


def analyse(analyser: SmsAnalyser, sms_text: str) -> None:
    start_time = time.perf_counter()
    try:
        analysis = analyser.analyse(sms_text)
    except ValueError as error:
        print(error)
        return
    print_analysis(analysis, time.perf_counter() - start_time)


def read_sms_from_keyboard() -> str | None:
    """Devolve a SMS escrita, ou None se o utilizador quiser sair."""
    try:
        typed_text = input(PROMPT_SYMBOL).strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if typed_text.lower() in EXIT_COMMANDS:
        return None
    return typed_text


def interactive_loop(analyser: SmsAnalyser) -> None:
    print("Escreva ou cole uma SMS e carregue Enter. Escreva 'sair' para terminar.")
    while True:
        sms_text = read_sms_from_keyboard()
        if sms_text is None:
            break
        if sms_text:
            analyse(analyser, sms_text)


def main() -> None:
    analyser = SmsAnalyser.from_disk()
    sms_from_arguments = " ".join(sys.argv[1:]).strip()

    if sms_from_arguments:
        analyse(analyser, sms_from_arguments)
    else:
        interactive_loop(analyser)


if __name__ == "__main__":
    main()
