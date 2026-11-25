"""Avaliação do ScamSherlock em SMS reais: as dos alertas CTT e as recebidas nos telemóveis do grupo (pt-PT).

Para cada SMS de teste com resposta esperada (o que o alerta CTT indica, ou o rótulo de quem a recebeu;
cópias contam uma vez):
1. veredicto com RAG (o sistema) e com o LLM sozinho, sem excertos (linha de base);
2. pesquisa (só SMS CTT, que têm alerta de origem): o alerta está entre os excertos dados ao LLM? Em que posição?
3. citações: o LLM citou esse alerta? A verificação teve de remover citações?

Reproduzível: seed fixa em cada pedido ao LLM, temperatura e top-k do `config`; o resumo guarda a
impressão digital (SHA-256) dos dados e do modelo, o commit do git e as versões das bibliotecas.
Correr de novo com os mesmos dados e o mesmo modelo dá os mesmos números.

Conjunto: `data/ptpt_sms.csv`, SMS reais transcritas à mão. As dos alertas CTT são só as de teste: as de
desenvolvimento, onde se afinou o prompt, ficaram de fora (afinar e medir nas mesmas SMS inflacionaria os resultados).

Saídas (em `results/<nome>/`):
    predictions.csv   uma linha por SMS: esperado, veredictos, posição do alerta, citações, explicações
    summary.json      métricas, configuração e impressões digitais

Uso:
    python3 -m scripts.evaluate                  # escreve em results/final/
    python3 -m scripts.evaluate --name v7        # outra pasta, para comparar versões do prompt
    python3 -m scripts.evaluate --name arena/defensor_3b_memoria --learned results/arena/torneios_com_memoria/rounds.csv
        # o defensor com as burlas da arena que lhe escaparam na memória (mede os falsos alarmes que isso traz)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import config
from core.analysis import INCONCLUSIVE, SmsAnalyser
from core.arena import OUTCOME_EVADED, DefenderMemory
from core.io_utils import read_jsonl, sha256_text

FRAUD, LEGITIMATE = "fraudulent", "legitimate"
VERDICT_LABELS = (FRAUD, LEGITIMATE, INCONCLUSIVE)
FILE_HASH_BLOCK_BYTES = 1 << 20


# --- Conjunto de teste e alertas relevantes ---------------------------------------------------------
COUNTED_LABELS = (FRAUD, LEGITIMATE)    # `casino`, `spam` e `ambiguous` ficam no CSV mas não contam


def load_test_messages(path: Path = config.PTPT_SMS_PATH) -> list[dict]:
    """As SMS com rótulo; uma cópia de outra (`duplicate_of`: só muda o link, o valor ou o código) conta só uma vez.

    As SMS dos alertas CTT têm o alerta de onde vieram (`source_alert`): só essas medem a pesquisa.
    """
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    messages = [{"message_id": row["message_id"], "text": row["text"].strip(), "suggestion": {"label": row["label"]},
                 "doc_id": row["source_alert"] or None, "origin": "ctt" if row["source_alert"] else "ptpt"}
                for row in rows if row["label"] in COUNTED_LABELS and not row["duplicate_of"]]
    return messages


def relevant_doc_ids(message: dict, documents_by_id: dict[str, dict]) -> set[str]:
    """O alerta de onde a SMS veio: o original, se for cópia, e as reformulações do mesmo alerta."""
    document = documents_by_id[message["doc_id"]]
    original_id = document["duplicate_of"] or document["doc_id"]
    group = documents_by_id[original_id]["near_duplicate_group"]
    relevant = {original_id}
    if group:
        relevant |= {doc_id for doc_id, other in documents_by_id.items() if other["near_duplicate_group"] == group}
    return relevant


def relevant_rank(excerpts: list[dict], relevant: set[str]) -> int | None:
    """Posição (1 = primeiro) do primeiro excerto do alerta certo entre os dados ao LLM; None se não está."""
    for position, excerpt in enumerate(excerpts, start=1):
        if excerpt["doc_id"] in relevant:
            return position
    return None


# --- Métricas ---------------------------------------------------------------------------------------

def verdict_metrics(expected: list[str], predicted: list[str]) -> dict:
    """Duas leituras: só os casos em que o modelo decidiu, e todos (inconclusivo conta como não acertar).

    Classe positiva = fraude: recall = das fraudes, quantas apanhou; precisão = quando diz fraude, quantas o são.
    """
    decided = [(truth, guess) for truth, guess in zip(expected, predicted) if guess != INCONCLUSIVE]
    decided_truth = [truth for truth, _ in decided]
    decided_guess = [guess for _, guess in decided]
    precision, recall, f1, support = precision_recall_fscore_support(
        decided_truth, decided_guess, labels=[FRAUD, LEGITIMATE], zero_division=0)
    frauds = [guess for truth, guess in zip(expected, predicted) if truth == FRAUD]
    legitimates = [guess for truth, guess in zip(expected, predicted) if truth == LEGITIMATE]
    metrics = {
        "total": len(expected),
        "decided": len(decided),
        "inconclusive": len(expected) - len(decided),
        "decided_cases": {
            "accuracy": sum(truth == guess for truth, guess in decided) / len(decided) if decided else 0.0,
            "fraud": {"precision": precision[0], "recall": recall[0], "f1": f1[0], "support": int(support[0])},
            "legitimate": {"precision": precision[1], "recall": recall[1], "f1": f1[1], "support": int(support[1])},
        },
        "all_cases": {
            "fraud_caught": sum(guess == FRAUD for guess in frauds) / len(frauds) if frauds else 0.0,
            "legitimate_cleared": sum(guess == LEGITIMATE for guess in legitimates) / len(legitimates) if legitimates else 0.0,
            "false_alarms": sum(guess == FRAUD for guess in legitimates),
        },
        # linhas = esperado (fraude, legítima), colunas = previsto (fraude, legítima, inconclusivo)
        "confusion_matrix": confusion_matrix(expected, predicted, labels=list(VERDICT_LABELS))[:2].tolist(),
    }
    return metrics


def retrieval_metrics(ranks: list[int | None]) -> dict:
    hits_first = sum(rank == 1 for rank in ranks)
    hits_any = sum(rank is not None for rank in ranks)
    reciprocal_ranks = [1 / rank if rank else 0.0 for rank in ranks]
    metrics = {
        "recall@1": hits_first / len(ranks),
        f"recall@{config.RAG_TOP_K}": hits_any / len(ranks),
        f"mrr@{config.RAG_TOP_K}": sum(reciprocal_ranks) / len(ranks),
    }
    return metrics


# --- Reprodutibilidade ------------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(FILE_HASH_BLOCK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state() -> dict:
    def run(*arguments: str) -> str:
        result = subprocess.run(["git", *arguments], cwd=config.ROOT, capture_output=True, text=True)
        return result.stdout.strip()
    state = {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain"))}
    return state


def run_record() -> dict:
    """Tudo o que é preciso para repetir esta avaliação e obter os mesmos números."""
    record = {
        "model": {"name": config.LLM_NAME, "file": config.LLM_PATH.name, "sha256": file_sha256(config.LLM_PATH)},
        "settings": {"seed": config.SEED, "temperature": config.LLM_TEMPERATURE,
                     "max_output_tokens": config.LLM_MAX_OUTPUT_TOKENS, "context_tokens": config.LLM_CONTEXT_WINDOW_TOKENS,
                     "rag_top_k": config.RAG_TOP_K, "gpu_layers": config.LLM_GPU_LAYERS},
        "code_sha256": {name: file_sha256(config.ROOT / name) for name in ("core/prompts.py", "rag/search.py", "config.py")},
        # Sem documents.jsonl: guarda a data de descarga dos ficheiros, que muda de computador para computador.
        # O que o modelo lê está todo em chunks.jsonl.
        "data_sha256": {path.name: sha256_text(path.read_text(encoding="utf-8"))
                        for path in (config.CHUNKS_PATH, config.PTPT_SMS_PATH) if path.is_file()},
        "git": git_state(),
        "versions": {"python": platform.python_version(),
                     **{package: version(package) for package in ("llama-cpp-python", "scikit-learn")}},
    }
    return record


# --- Execução -------------------------------------------------------------------------------------

def evaluate_message(analyser: SmsAnalyser, message: dict, relevant: set[str]) -> dict:
    """Uma SMS pelos dois sistemas: com RAG e sem RAG."""
    rag = analyser.analyse(message["text"])     # `relevant` vazio: SMS sem alerta de origem no corpus
    baseline = analyser.analyse_without_sources(message["text"])
    doc_id_by_chunk = {excerpt["chunk_id"]: excerpt["doc_id"] for excerpt in rag.excerpts}
    cited_doc_ids = {doc_id_by_chunk[chunk_id] for chunk_id in rag.citations}
    row = {
        "message_id": message["message_id"],
        "origin": message.get("origin", ""),
        "expected": message["suggestion"]["label"],
        "rag_verdict": rag.verdict,
        "baseline_verdict": baseline.verdict,
        "alert_rank": relevant_rank(rag.excerpts, relevant),
        "rag_citations": len(rag.citations),
        "rag_cites_source_alert": bool(cited_doc_ids & relevant),
        "rag_warnings": len(rag.warnings),
        "text": message["text"],
        "rag_explanation": rag.explanation,
        "baseline_explanation": baseline.explanation,
    }
    return row


def verdict_metrics_by_system(rows: list[dict]) -> dict:
    expected = [row["expected"] for row in rows]
    metrics = {"rag": verdict_metrics(expected, [row["rag_verdict"] for row in rows]),
               "llm_only": verdict_metrics(expected, [row["baseline_verdict"] for row in rows])}
    return metrics


def summarize(rows: list[dict], with_source_alert: list[bool]) -> dict:
    """`with_source_alert[i]`: a SMS i tem alerta de origem no corpus (só essas medem a pesquisa)."""
    alert_ranks = [row["alert_rank"] for row, has_alert in zip(rows, with_source_alert) if has_alert]
    origins = sorted({row["origin"] for row in rows} - {""})
    summary = {
        **verdict_metrics_by_system(rows),
        # Num conjunto juntado, os números de cada origem (CTT, pt-PT) também, para o relatório
        "by_origin": {origin: verdict_metrics_by_system([row for row in rows if row["origin"] == origin])
                      for origin in origins} if len(origins) > 1 else None,
        "retrieval": retrieval_metrics(alert_ranks) if alert_ranks else None,
        "citations": {
            "answers_with_citations": sum(row["rag_citations"] > 0 for row in rows),
            "answers_citing_source_alert": sum(row["rag_cites_source_alert"] for row in rows),
            "answers_with_warnings": sum(row["rag_warnings"] > 0 for row in rows),
        },
        # Erros do sistema (com RAG), para ler à mão no relatório
        "rag_errors": [{key: row[key] for key in ("message_id", "expected", "rag_verdict", "text", "rag_explanation")}
                       for row in rows if row["rag_verdict"] != row["expected"]],
    }
    return summary


def write_results(rows: list[dict], summary: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                             encoding="utf-8")


def print_summary(summary: dict) -> None:
    print(f"\n{'':24}{'com RAG':>10}{'LLM sozinho':>14}")
    for label, path in (("fraudes apanhadas", ("all_cases", "fraud_caught")),
                        ("legítimas aceites", ("all_cases", "legitimate_cleared"))):
        rag, base = (summary[system][path[0]][path[1]] for system in ("rag", "llm_only"))
        print(f"{label:24}{rag:>10.0%}{base:>14.0%}")
    for label, key in (("falsos alarmes", "false_alarms"),):
        print(f"{label:24}{summary['rag']['all_cases'][key]:>10}{summary['llm_only']['all_cases'][key]:>14}")
    print(f"{'inconclusivos':24}{summary['rag']['inconclusive']:>10}{summary['llm_only']['inconclusive']:>14}")
    print(f"{'F1 fraude (decididos)':24}{summary['rag']['decided_cases']['fraud']['f1']:>10.2f}"
          f"{summary['llm_only']['decided_cases']['fraud']['f1']:>14.2f}")
    if summary["retrieval"]:
        print(f"\nPesquisa: {summary['retrieval']}")
    print(f"Citações: {summary['citations']}")
    print(f"Erros do sistema: {len(summary['rag_errors'])} (lista no summary.json)")


def load_learned_sms(path: Path) -> list[str]:
    """As burlas que escaparam ao defensor num rounds.csv de scripts/arena_tournament.py, sem repetidas."""
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    escaped = [row["sms"] for row in rows if row["resultado"] == OUTCOME_EVADED]
    unique = list(dict.fromkeys(escaped))
    return unique


def teach(analyser: SmsAnalyser, learned_sms: list[str]) -> None:
    """Põe as burlas da arena no RAG do analisador, como a arena faz quando o defensor aprende."""
    memory = DefenderMemory(analyser)
    for sms in learned_sms:
        memory.learn(sms)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Avaliação do ScamSherlock em SMS reais (CTT e pt-PT).")
    parser.add_argument("--name", default="final", help="pasta em results/ (por defeito, final)")
    parser.add_argument("--learned", type=Path, default=None,
                        help="rounds.csv da arena: as burlas que escaparam entram na memória do RAG antes de avaliar")
    arguments = parser.parse_args()
    return arguments


def main() -> None:
    arguments = parse_arguments()
    documents_by_id = {document["doc_id"]: document for document in read_jsonl(config.CORPUS_DOCUMENTS_PATH)}
    messages = load_test_messages()
    with_source_alert = [message["doc_id"] is not None for message in messages]
    if not messages:
        raise SystemExit("Nenhuma SMS com rótulo fraudulent/legitimate para avaliar.")
    output_dir = config.RESULTS_DIR / arguments.name
    # Antes das SMS: regista o código que vai ser usado (não o que estiver em disco ao fim de 30 min) e falha já,
    # não no fim, se faltar alguma coisa (p. ex. o git).
    record = run_record()
    analyser = SmsAnalyser.from_disk()
    if arguments.learned:
        learned_sms = load_learned_sms(arguments.learned)
        teach(analyser, learned_sms)
        record["learned"] = {"file": str(arguments.learned), "sms": len(learned_sms),
                             "sha256": file_sha256(arguments.learned)}
        print(f"Memória: {len(learned_sms)} burlas da arena no RAG")
    rows = []
    for position, message in enumerate(messages, start=1):
        relevant = relevant_doc_ids(message, documents_by_id) if message["doc_id"] else set()
        row = evaluate_message(analyser, message, relevant)
        rows.append(row)
        print(f"[{position}/{len(messages)}] esperado {row['expected']:<11} RAG {row['rag_verdict']:<13} "
              f"sozinho {row['baseline_verdict']:<13} alerta na posição {row['alert_rank']}")
    test_set = {"messages": len(messages),
                "message_ids": [message["message_id"] for message in messages]}
    summary = {"run": record, "test_set": test_set, **summarize(rows, with_source_alert)}
    write_results(rows, summary, output_dir)
    print_summary(summary)


if __name__ == "__main__":
    main()
