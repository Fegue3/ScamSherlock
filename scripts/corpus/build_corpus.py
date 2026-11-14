"""PREPARAÇÃO: constrói o corpus do ScamSherlock, de forma reproduzível.

Passos (cada um salta o que já está feito ou reescreve as suas saídas, por isso pode ser repetido):
    1. fetch_corpus        descarrega as fontes do manifesto           (Internet; só o que falta)
    2. transcribe_ctt_sms  transcreve as capturas de SMS dos CTT       (modelo de visão; só o que falta)
    3. rag.ingest          → data/corpus/documents.jsonl               (offline)
    4. rag.chunking        → data/corpus/chunks.jsonl                  (offline)
    5. dataset.sms         → data/corpus/sms.jsonl                     (offline)
    6. validação dos três ficheiros

Com os ficheiros de 1–2 já em disco, nada acede à Internet nem a modelos.

Uso:
    python3 -m scripts.corpus.build_corpus
    python3 -m scripts.corpus.build_corpus --refresh              # guarda o corpus em data/corpus_backup_<data>/ e refaz do zero
    python3 -m scripts.corpus.build_corpus --skip-transcription   # sem modelo de visão: corpus sem SMS novas
"""

import argparse
import shutil
import sys
from datetime import datetime

import config
from dataset import sms
from rag import chunking, ingest
from scripts.corpus import fetch_corpus, transcribe_ctt_sms


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Constrói o corpus do ScamSherlock.")
    parser.add_argument("--refresh", action="store_true",
                        help="guardar o corpus existente numa cópia de segurança e voltar a descarregar e transcrever tudo")
    parser.add_argument("--skip-transcription", action="store_true",
                        help="não transcrever capturas novas (não precisa do modelo de visão)")
    return parser.parse_args()


def build_offline() -> list[str]:
    """Passos 3–6 (sem Internet). Devolve os erros de validação."""
    print("== 3/6 Documentos")
    documents = ingest.main()
    print("\n== 4/6 Chunks")
    chunks = chunking.main()
    print("\n== 5/6 SMS de teste")
    messages = sms.main()
    print("\n== 6/6 Validação")
    errors = (ingest.validate_documents(documents)
              + chunking.validate_chunks(chunks, documents, chunking.ChunkingParameters.from_config())
              + sms.validate_sms(messages))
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

    print("== 1/6 Descarregar fontes")
    fetch_corpus.main()

    print("\n== 2/6 Transcrever capturas de SMS dos CTT")
    if arguments.skip_transcription:
        print("(saltado)")
    else:
        transcribe_ctt_sms.main()

    print()
    errors = build_offline()
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
