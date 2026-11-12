"""PREPARAÇÃO: recria o corpus documental do zero, de forma reproduzível.

Passos (cada um salta o que já está feito, por isso pode ser repetido):
    1. fetch_corpus       descarrega as fontes do manifesto            (Internet)
    2. transcribe_ctt_sms transcreve as capturas de SMS dos CTT        (Internet + LLM com visão)
    3. rag.ingest         gera data/corpus/documents.jsonl             (offline)

Uso:
    python3 scripts/build_corpus.py
    python3 scripts/build_corpus.py --refresh              # apaga o corpus e refaz tudo do zero
    python3 scripts/build_corpus.py --skip-transcription   # sem modelo de visão: corpus sem exemplos de SMS
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from rag import ingest  # noqa: E402
from scripts import fetch_corpus, transcribe_ctt_sms  # noqa: E402


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recria o corpus documental do ScamSherlock.")
    parser.add_argument("--refresh", action="store_true",
                        help="apagar o corpus existente e voltar a descarregar e transcrever tudo")
    parser.add_argument("--skip-transcription", action="store_true",
                        help="não transcrever as capturas de SMS (não precisa do modelo de visão)")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    if arguments.refresh and config.CORPUS_DIR.exists():
        print(f"== A apagar {config.CORPUS_DIR} para refazer tudo do zero\n")
        shutil.rmtree(config.CORPUS_DIR)

    print("== 1/3 Descarregar fontes")
    fetch_corpus.main()

    print("\n== 2/3 Transcrever capturas de SMS dos CTT")
    if arguments.skip_transcription:
        print("(saltado)")
    else:
        transcribe_ctt_sms.main()

    print("\n== 3/3 Gerar documentos")
    ingest.main()


if __name__ == "__main__":
    main()
