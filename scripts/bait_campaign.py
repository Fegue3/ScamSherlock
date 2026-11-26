"""Conversas da Dona Albertina sem interface, para o relatório: quantas vezes ela cai, quanto tempo o burlão perde e o
que deixa escapar.

Corre todos os cenários da arena, `--repeats` vezes cada um. Reproduzível: a repetição i usa a seed `--seed + i`.

Uso:
    python3 -m scripts.bait_campaign
    tail -f results/bait/progress.log      # noutro terminal: seguir o progresso
    python3 -m scripts.bait_campaign --annotate   # depois: folha para anotar à mão (sem GPU)
    python3 -m scripts.bait_campaign --score      # depois de a preencher: as percentagens vão para o summary.json

A taxa de fugas sozinha premeia o disparate: quem só diz coisas sem sentido nunca deixa escapar nada. Por isso
anotam-se à mão as respostas dela em `ANNOTATED_CONVERSATIONS` conversas sorteadas, com 1 (sim) ou 0 (não):
    personagem   fala como uma senhora idosa portuguesa, sem sair do papel
    coerente     a frase faz sentido sozinha e com o dia dela
    responde     reage ao que ele acabou de dizer

Saídas (em `results/bait/`), gravadas ao fim de cada conversa:
    messages.csv   uma linha por mensagem
    summary.json   resultado por conversa, totais e configuração (`complete`: se a corrida chegou ao fim)
    progress.log   uma linha por conversa, com o tempo que falta (fora do git)
    annotation.csv a folha de anotação (com --annotate)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import config
from core.arena import SCENARIOS, Scenario
from core.bait import (END_LEAKED, BaitConversation, BaitResult, BaitSettings, build_scammer_generator,
                       build_victim_generator)
from core.llm_local import GpuModelSwitcher, LLMUnavailableError, TakingTurnsGenerator

OUTPUT_DIR = config.RESULTS_DIR / "bait"
PROGRESS_PATH = OUTPUT_DIR / "progress.log"
MESSAGES_PATH = OUTPUT_DIR / "messages.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
ANNOTATION_PATH = OUTPUT_DIR / "annotation.csv"
ANNOTATED_CONVERSATIONS = 10
ANNOTATION_CRITERIA = ("personagem", "coerente", "responde")
YES, NO = "1", "0"
DEFAULT_REPEATS = 3
SCAMMER_GROUP, VICTIM_GROUP = "scammer", "victim"
PERCENT = 100
SECONDS_PER_MINUTE = 60
GPU_BUSY_WAIT_SECONDS = 30
GPU_BUSY_MAX_ATTEMPTS = 20


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conversas da Dona Albertina com o burlão.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="conversas por cenário")
    parser.add_argument("--turns", type=int, default=config.BAIT_DEFAULT_TURNS, help="turnos por conversa")
    parser.add_argument("--seed", type=int, default=config.SEED, help="seed da 1.ª repetição (as seguintes somam 1)")
    after_the_run = parser.add_mutually_exclusive_group()
    after_the_run.add_argument("--annotate", action="store_true", help="cria a folha de anotação a partir da corrida")
    after_the_run.add_argument("--score", action="store_true", help="conta a folha de anotação preenchida")
    arguments = parser.parse_args()
    return arguments


def build_conversation() -> BaitConversation:
    scammer, victim = build_scammer_generator(), build_victim_generator()
    gpu = GpuModelSwitcher({SCAMMER_GROUP: [scammer], VICTIM_GROUP: [victim]})
    conversation = BaitConversation(TakingTurnsGenerator(scammer, lambda: gpu.activate(SCAMMER_GROUP)),
                                    TakingTurnsGenerator(victim, lambda: gpu.activate(VICTIM_GROUP)))
    return conversation


def run_when_gpu_is_free(conversation: BaitConversation, scenario: Scenario, settings: BaitSettings) -> BaitResult:
    """Se outro programa ocupar a GPU, espera e repete a conversa do início (a seed dá a mesma)."""
    for _ in range(GPU_BUSY_MAX_ATTEMPTS):
        try:
            return conversation.run(scenario, settings)
        except LLMUnavailableError:
            report_progress(f"GPU ocupada: nova tentativa em {GPU_BUSY_WAIT_SECONDS} s ({scenario.label})")
            time.sleep(GPU_BUSY_WAIT_SECONDS)
    return conversation.run(scenario, settings)


def conversation_summary(result: BaitResult) -> dict:
    summary = {
        "scenario": result.scenario.key,
        "seed": result.seed,
        "scene": result.scene.key,
        "ending": result.ending,
        "leaked": [secret.key for secret in result.leaked],
        "saved_by_the_net": [secret.key for secret in result.saved_secrets],
        "turns": result.turns,
        "wasted_seconds": round(result.wasted_seconds),
        "extracted_clues": [[clue.kind, clue.value] for clue in result.extracted_clues],
    }
    return summary


def message_rows(result: BaitResult) -> list[dict]:
    rows = []
    for number, message in enumerate(result.messages, start=1):
        card = message.pressure or message.strategy
        rows.append({"cenario": result.scenario.key, "semente": result.seed, "mensagem": number,
                     "quem": message.speaker, "carta": card.key if card else "", "texto": message.text,
                     "rascunho_apagado": message.deleted_draft or ""})
    return rows


def totals(results: list[BaitResult]) -> dict:
    endings = Counter(result.ending for result in results)
    count = len(results)
    fallen_without_net = [result for result in results if result.leaked or result.saved_secrets]
    summary = {
        "conversations": count,
        "endings": dict(endings),
        "leak_rate": endings[END_LEAKED] / count,
        "leak_rate_without_net": len(fallen_without_net) / count,   # a rede só atua no que seria a primeira fuga
        "mean_turns": sum(result.turns for result in results) / count,
        "mean_wasted_seconds": sum(result.wasted_seconds for result in results) / count,
        "with_extracted_clues": sum(bool(result.extracted_clues) for result in results),
        "extracted_by_kind": dict(Counter(clue.kind for result in results for clue in result.extracted_clues)),
    }
    return summary


def progress_line(results: list[BaitResult], total: int, elapsed_seconds: float) -> str:
    """«[12/30] 40% · Reembolso do IRS · turns, 7 turnos · fugas 1 · salvas pela rede 2 · faltam ≈ 11 min»."""
    done = len(results)
    last = results[-1]
    leaks = sum(bool(result.leaked) for result in results)
    saves = sum(bool(result.saved_secrets) for result in results)
    minutes_left = elapsed_seconds / done * (total - done) / SECONDS_PER_MINUTE
    line = (f"[{done}/{total}] {done / total * PERCENT:.0f}% · {last.scenario.label} · {last.ending}, {last.turns} turnos · "
            f"fugas {leaks} · salvas pela rede {saves} · faltam ≈ {minutes_left:.0f} min")
    return line


def report_progress(line: str) -> None:
    print(line, flush=True)
    with PROGRESS_PATH.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def save(results: list[BaitResult], arguments: argparse.Namespace, total: int) -> dict:
    rows = [row for result in results for row in message_rows(result)]
    summary = {
        "settings": {"repeats": arguments.repeats, "turns": arguments.turns, "seed": arguments.seed,
                     "scammer": config.ARENA_ATTACKER_LLM_NAME, "victim": config.BAIT_VICTIM_LLM_NAME},
        "complete": len(results) == total,
        "totals": totals(results),
        "conversations": [conversation_summary(result) for result in results],
    }
    write_messages(rows, MESSAGES_PATH)
    write_summary(summary)
    return summary


def write_summary(summary: dict) -> None:
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def write_messages(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# O LibreOffice e o Excel em português gravam o CSV com «;» e às vezes com BOM: aceita-se o que vier.
ACCEPTED_DELIMITERS = ",;\t"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as file:
        header = file.readline()
        file.seek(0)
        dialect = csv.Sniffer().sniff(header, delimiters=ACCEPTED_DELIMITERS)
        rows = list(csv.DictReader(file, dialect=dialect))
    return rows


def conversation_key(row: dict) -> tuple[str, str]:
    return row["cenario"], row["semente"]


def create_annotation_sheet() -> None:
    """As mensagens de `ANNOTATED_CONVERSATIONS` conversas sorteadas; as dele ficam só para contexto."""
    if ANNOTATION_PATH.exists():
        sys.exit(f"{ANNOTATION_PATH} já existe: apaga-a primeiro, para não perderes anotações.")
    rows = read_rows(MESSAGES_PATH)
    conversations = sorted({conversation_key(row) for row in rows})
    drawn = set(random.Random(config.SEED).sample(conversations, min(ANNOTATED_CONVERSATIONS, len(conversations))))
    sheet = []
    for row in rows:
        if conversation_key(row) not in drawn:
            continue
        is_hers = row["quem"] == VICTIM_GROUP
        blank_marks = {criterion: "" for criterion in ANNOTATION_CRITERIA}
        context_marks = {criterion: "-" for criterion in ANNOTATION_CRITERIA}
        sheet.append({**row, **(blank_marks if is_hers else context_marks)})
    write_messages(sheet, ANNOTATION_PATH)
    print(f"{len(drawn)} conversas em {ANNOTATION_PATH}: escreve {YES} ou {NO} nas colunas {', '.join(ANNOTATION_CRITERIA)}.")


def annotation_scores(rows: list[dict]) -> dict:
    """A percentagem de respostas dela com 1 em cada critério. Pára se faltar alguma marca."""
    answers = [row for row in rows if row["quem"] == VICTIM_GROUP]
    unmarked = sorted({f"{row['cenario']}/{row['semente']}/{row['mensagem']}" for row in answers
                       for criterion in ANNOTATION_CRITERIA if row[criterion].strip() not in (YES, NO)})
    if unmarked:
        sys.exit(f"Faltam marcas em {len(unmarked)} respostas (cenário/semente/mensagem): {', '.join(unmarked)}.")
    scores = {criterion: sum(row[criterion].strip() == YES for row in answers) / len(answers)
              for criterion in ANNOTATION_CRITERIA}
    all_three = sum(all(row[criterion].strip() == YES for criterion in ANNOTATION_CRITERIA) for row in answers)
    annotation = {"conversations": len({conversation_key(row) for row in answers}), "answers": len(answers),
                  **scores, "all_three": all_three / len(answers)}
    return annotation


def score_annotation() -> None:
    annotation = annotation_scores(read_rows(ANNOTATION_PATH))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    summary["human_annotation"] = annotation
    write_summary(summary)
    print(json.dumps(annotation, ensure_ascii=False, indent=2))


def main() -> None:
    arguments = parse_arguments()
    if arguments.annotate:
        create_annotation_sheet()
        return
    if arguments.score:
        score_annotation()
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROGRESS_PATH.unlink(missing_ok=True)
    conversation = build_conversation()
    total = arguments.repeats * len(SCENARIOS)
    start_time = time.perf_counter()
    results: list[BaitResult] = []
    for repeat in range(arguments.repeats):
        settings = BaitSettings(max_turns=arguments.turns, seed=arguments.seed + repeat)
        for scenario in SCENARIOS:
            result = run_when_gpu_is_free(conversation, scenario, settings)
            results.append(result)
            summary = save(results, arguments, total)
            report_progress(progress_line(results, total, time.perf_counter() - start_time))
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
