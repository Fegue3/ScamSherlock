"""Experimentar o LLM local com SMS escritas à mão (ferramenta de desenvolvimento).

ATENÇÃO: nesta fase só existe o LLM. Ainda não há classificador, indícios por regras
nem RAG, por isso a resposta é uma opinião do modelo sem fontes, e não a análise final.

Uso:
    python3 scripts/try_sms.py                          # modo interativo
    python3 scripts/try_sms.py "Texto da SMS aqui"      # uma única SMS
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from core.llm_local import GenerationSettings, LlamaCppGenerator  # noqa: E402
from core.prompts import build_chat_messages  # noqa: E402

EXIT_COMMANDS = {"sair", "exit", "quit"}
PROMPT_SYMBOL = "\nSMS> "
ANSWER_MAX_TOKENS = 300
TASK = (
    "Explica ao utilizador, em 3 a 5 frases, que sinais de possível fraude a SMS apresenta "
    "(ou que não encontras sinais claros) e que precauções deve tomar. "
    "Nunca afirmes que a mensagem é segura nem que é fraude confirmada."
)


def analyse(generator: LlamaCppGenerator, sms_text: str) -> None:
    messages = build_chat_messages(TASK, sms_text)
    settings = GenerationSettings(max_tokens=ANSWER_MAX_TOKENS)

    start_time = time.perf_counter()
    answer = generator.generate(messages, settings)
    elapsed_seconds = time.perf_counter() - start_time

    print(f"\n{answer}\n[{config.LLM_NAME} | {elapsed_seconds:.1f}s]")


def read_sms_from_keyboard() -> str | None:
    """Devolve a SMS escrita, ou None se o utilizador quiser sair."""
    try:
        typed_text = input(PROMPT_SYMBOL).strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if typed_text.lower() in EXIT_COMMANDS:
        return None
    return typed_text


def interactive_loop(generator: LlamaCppGenerator) -> None:
    print("Escreva ou cole uma SMS e carregue Enter. Escreva 'sair' para terminar.")
    while True:
        sms_text = read_sms_from_keyboard()
        if sms_text is None:
            break
        if sms_text:
            analyse(generator, sms_text)


def main() -> None:
    generator = LlamaCppGenerator()
    sms_from_arguments = " ".join(sys.argv[1:]).strip()

    if sms_from_arguments:
        analyse(generator, sms_from_arguments)
    else:
        interactive_loop(generator)


if __name__ == "__main__":
    main()
