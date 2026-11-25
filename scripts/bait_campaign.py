"""Conversas da Dona Albertina sem interface, para o relatório: quantas vezes ela cai, quanto tempo o burlão perde e o
que deixa escapar.

Corre todos os cenários da arena, `--repeats` vezes cada um. Reproduzível: a repetição i usa a seed `--seed + i`.

Uso:
    python3 -m scripts.bait_campaign

Saídas (em `results/bait/`):
    messages.csv   uma linha por mensagem
    summary.json   resultado por conversa, totais e configuração
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import config
from core.arena import SCENARIOS
from core.bait import (END_LEAKED, BaitConversation, BaitResult, BaitSettings, build_scammer_generator,
                       build_victim_generator)
from core.llm_local import GpuModelSwitcher, TakingTurnsGenerator

OUTPUT_DIR = config.RESULTS_DIR / "bait"
DEFAULT_REPEATS = 3
SCAMMER_GROUP, VICTIM_GROUP = "scammer", "victim"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Conversas da Dona Albertina com o burlão.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="conversas por cenário")
    parser.add_argument("--turns", type=int, default=config.BAIT_DEFAULT_TURNS, help="turnos por conversa")
    parser.add_argument("--seed", type=int, default=config.SEED, help="seed da 1.ª repetição (as seguintes somam 1)")
    arguments = parser.parse_args()
    return arguments


def build_conversation() -> BaitConversation:
    scammer, victim = build_scammer_generator(), build_victim_generator()
    gpu = GpuModelSwitcher({SCAMMER_GROUP: [scammer], VICTIM_GROUP: [victim]})
    conversation = BaitConversation(TakingTurnsGenerator(scammer, lambda: gpu.activate(SCAMMER_GROUP)),
                                    TakingTurnsGenerator(victim, lambda: gpu.activate(VICTIM_GROUP)))
    return conversation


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


def write_messages(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_arguments()
    conversation = build_conversation()
    results: list[BaitResult] = []
    for repeat in range(arguments.repeats):
        settings = BaitSettings(max_turns=arguments.turns, seed=arguments.seed + repeat)
        for scenario in SCENARIOS:
            result = conversation.run(scenario, settings)
            results.append(result)
            print(f"[{repeat + 1}] {scenario.label:<20} {result.ending:<8} {result.turns} turnos", flush=True)

    rows = [row for result in results for row in message_rows(result)]
    summary = {
        "settings": {"repeats": arguments.repeats, "turns": arguments.turns, "seed": arguments.seed,
                     "scammer": config.ARENA_ATTACKER_LLM_NAME, "victim": config.BAIT_VICTIM_LLM_NAME},
        "totals": totals(results),
        "conversations": [conversation_summary(result) for result in results],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_messages(rows, OUTPUT_DIR / "messages.csv")
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["totals"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
