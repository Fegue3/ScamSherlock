"""PREPARAÇÃO: constrói o corpus do ScamSherlock, de forma reproduzível.

Passos (cada um salta o que já está feito ou reescreve as suas saídas, por isso pode ser repetido):
    1. fetch_corpus        descarrega as fontes do manifesto           (Internet; só o que falta)
    2. rag.ingest          → data/corpus/documents.jsonl               (offline)
    3. rag.chunking        → data/corpus/chunks.jsonl                  (offline)
    4. validação dos dois ficheiros

Com os ficheiros de 1 já em disco, nada acede à Internet.
As SMS de teste não saem daqui: estão em data/ptpt_sms.csv, transcritas por um LLM e rotuladas à mão.

Uso:
    python3 -m scripts.corpus.build_corpus
    python3 -m scripts.corpus.build_corpus --refresh   # guarda o corpus em data/corpus_backup_<data>/ e refaz do zero
"""

import argparse
import shutil
import sys
from datetime import datetime

import config
from rag import chunking, ingest
from scripts.corpus import fetch_corpus


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constrói o corpus do ScamSherlock.")
    parser.add_argument("--refresh", action="store_true",
                        help="guardar o corpus existente numa cópia de segurança e voltar a descarregar tudo")
    return parser.parse_args()


def build_offline() -> list[str]:
    """Passos 2–4 (sem Internet). Devolve os erros de validação."""
    print("== 2/4 Documentos")
    documents = ingest.main()
    print("\n== 3/4 Chunks")
    chunks = chunking.main()
    print("\n== 4/4 Validação")
    errors = (ingest.validate_documents(documents)
              + chunking.validate_chunks(chunks, documents, chunking.ChunkingParameters.from_config()))
    for error in errors:
        print(f"[ERRO] {error}")
    print(f"Erros de validação: {len(errors)}")
    return errors


def main() -> None:
    arguments = parse_arguments()

    if arguments.refresh and config.CORPUS_DIR.exists():
        # Os sites mudam: um original apagado não se recupera. Guarda-se uma cópia em vez de apagar.
        backup_dir = config.DATA_DIR / f"corpus_backup_{datetime.now():%Y%m%d_%H%M%S}"
        print(f"== A mover {config.CORPUS_DIR} para {backup_dir} e a refazer tudo do zero\n")
        shutil.move(config.CORPUS_DIR, backup_dir)

    print("== 1/4 Descarregar fontes")
    fetch_corpus.main()

    print()
    errors = build_offline()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
