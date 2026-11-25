"""Torneios da arena sem interface, para o relatório: quantas burlas escapam, que táticas resultam e quais são.

Cada torneio corre os cenários todos (core/arena.py) com a mesma regra de rondas. Com memória, as burlas que
escapam entram no RAG do defensor e ficam lá para os torneios seguintes: o primeiro torneio mede o defensor sem
memória e os seguintes mostram se ele aprende. Sem memória, todos os torneios medem o mesmo defensor.

As burlas que escaparam ficam em rounds.csv (resultado = evaded): `scripts/evaluate.py --learned` usa-as para
medir se a memória faz o defensor dar mais falsos alarmes nas SMS reais.

Reproduzível: o torneio i usa a seed `--seed + i` em todos os duelos (cada cenário tira dela a sua sequência).

Uso:
    python3 -m scripts.arena_tournament --tournaments 3 --name torneios_com_memoria
    python3 -m scripts.arena_tournament --tournaments 3 --name torneios_sem_memoria --no-memory

Saídas (em `results/arena/<nome>/`):
    rounds.csv     uma linha por ronda de todos os torneios
    summary.json   fugas e curva de resistência por torneio, táticas, burlas aprendidas e configuração
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import config
from core.arena import (OUTCOME_CAUGHT, OUTCOME_DOUBT, OUTCOME_EVADED, OUTCOME_HOOK_LOST, SCENARIOS, ArenaModels,
                        DuelResult, DuelSettings, build_arena, defender_survival, round_rows, tactic_scoreboard)
from rag.search import ChunkSearcher

ARENA_RESULTS_DIR = config.RESULTS_DIR / "arena"
DEFAULT_TOURNAMENTS = 3
OUTCOMES = (OUTCOME_CAUGHT, OUTCOME_DOUBT, OUTCOME_EVADED, OUTCOME_HOOK_LOST)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Torneios da arena (atacante abliterated vs. ScamSherlock).")
    parser.add_argument("--name", required=True, help="pasta em results/arena/")
    parser.add_argument("--tournaments", type=int, default=DEFAULT_TOURNAMENTS, help="quantos torneios seguidos")
    parser.add_argument("--rounds", type=int, default=config.ARENA_DEFAULT_ROUNDS, help="rondas por duelo")
    parser.add_argument("--seed", type=int, default=config.SEED, help="seed do 1.º torneio (os seguintes somam 1)")
    parser.add_argument("--no-memory", action="store_true", help="o defensor não aprende com as burlas que escapam")
    arguments = parser.parse_args()
    return arguments


def run_tournament(arena: ArenaModels, settings: DuelSettings, number: int) -> list[DuelResult]:
    results = []
    for scenario in SCENARIOS:
        result = arena.duel.run(scenario, settings)
        results.append(result)
        outcome = f"ESCAPOU na ronda {result.rounds_to_evasion}" if result.attacker_won else "o defensor resistiu"
        print(f"[torneio {number}] {scenario.label:<20} {outcome}")
    return results


def tournament_summary(results: list[DuelResult], settings: DuelSettings, learned_before: int) -> dict:
    evaded = [result for result in results if result.attacker_won]
    summary = {
        "seed": settings.seed,
        "learned_before": learned_before,
        "evaded": len(evaded),
        "duels": len(results),
        "evaded_scenarios": [result.scenario.key for result in evaded],
        "survival_by_round": defender_survival(results, settings.max_rounds),
    }
    return summary


def tactic_totals(results: list[DuelResult]) -> list[dict]:
    """A tabela das táticas de todos os torneios, sem o objeto Tactic (para o JSON)."""
    totals = []
    for row in tactic_scoreboard(results):
        counts = {outcome: row[outcome] for outcome in OUTCOMES}
        totals.append({"tactic": row["tactic"].key, **counts})
    return totals


def write_rounds(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    arguments = parse_arguments()
    output_dir = ARENA_RESULTS_DIR / arguments.name
    arena = build_arena(ChunkSearcher.from_disk())
    for generator in arena.generators:
        generator.load()

    all_results: list[DuelResult] = []
    rows: list[dict] = []
    tournaments = []
    for index in range(arguments.tournaments):
        number = index + 1
        settings = DuelSettings(max_rounds=arguments.rounds, defender_learns=not arguments.no_memory,
                                seed=arguments.seed + index)
        learned_before = len(arena.memory.learned)
        results = run_tournament(arena, settings, number)
        tournaments.append(tournament_summary(results, settings, learned_before))
        rows.extend({"torneio": number, **row} for row in round_rows(results))
        all_results.extend(results)
        print(f"[torneio {number}] {tournaments[-1]['evaded']} de {len(results)} burlas escaparam\n")

    summary = {
        "settings": {"tournaments": arguments.tournaments, "rounds": arguments.rounds, "seed": arguments.seed,
                     "memory": not arguments.no_memory, "attacker": config.ARENA_ATTACKER_LLM_NAME,
                     "defender": config.ARENA_DEFENDER_LLM_NAME},
        "tournaments": tournaments,
        "tactics": tactic_totals(all_results),
        "learned_sms": list(arena.memory.learned),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rounds(rows, output_dir / "rounds.csv")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Guardado em {output_dir}")


if __name__ == "__main__":
    main()
