"""PREPARAÇÃO (requer Internet): descarrega as fontes do corpus para `data/corpus/raw/`.

Lê `data/sources_manifest.json` e descarrega cada documento que ainda não exista.
Se um site falhar (p. ex. certificado TLS), indica onde guardar o ficheiro à mão,
pelo browser. A aplicação nunca chama este script.

Uso:
    python3 scripts/fetch_corpus.py
"""

import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from rag.downloader import fetch_bytes  # noqa: E402
from rag.sources import DocumentSpec, load_sources  # noqa: E402


def fetch_document(document: DocumentSpec) -> bool:
    """Devolve True se o ficheiro ficou disponível em disco."""
    if document.raw_path.is_file():
        print(f"[ok]    já existe: {document.file}")
        return True
    try:
        content = fetch_bytes(document.url)
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"[FALHA] {document.file}: {error}")
        print(f"        Abrir {document.url} no browser e guardar como {document.raw_path}")
        return False
    document.raw_path.write_bytes(content)
    print(f"[ok]    descarregado: {document.file}")
    return True


def main() -> None:
    config.CORPUS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed_files = []
    for source in load_sources():
        for document in source.documents:
            if not fetch_document(document):
                failed_files.append(document.file)

    print(f"\nFalharam {len(failed_files)} ficheiro(s): {', '.join(failed_files) or 'nenhum'}")


if __name__ == "__main__":
    main()
