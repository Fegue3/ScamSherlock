"""PREPARAÇÃO (requer Internet): descarrega as fontes do corpus para `data/corpus/raw/`.

Lê `data/sources_manifest.json` e descarrega cada documento que ainda não exista.
Se um site falhar (p. ex. certificado TLS), indica onde guardar o ficheiro à mão,
pelo browser. A aplicação nunca chama este script.

Uso:
    python3 -m scripts.corpus.fetch_corpus
"""

import urllib.error
import urllib.parse
import urllib.request

import config
from rag.sources import DocumentSpec, load_sources

# Caracteres que já têm significado num URL e não devem ser codificados.
URL_RESERVED_CHARACTERS = ":/?&=%#"


def encode_url(url: str) -> str:
    """Codifica espaços e acentos (p. ex. «Captura de ecrã.png»), que o urllib não aceita."""
    return urllib.parse.quote(url, safe=URL_RESERVED_CHARACTERS)


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(encode_url(url), headers={"User-Agent": config.CORPUS_FETCH_USER_AGENT})
    with urllib.request.urlopen(request, timeout=config.CORPUS_FETCH_TIMEOUT_SECONDS) as response:
        return response.read()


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
