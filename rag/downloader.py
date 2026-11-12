"""Download HTTP usado só na PREPARAÇÃO do corpus (nunca durante a análise de uma SMS)."""

import urllib.parse
import urllib.request

import config

# Caracteres que já têm significado num URL e não devem ser codificados.
URL_RESERVED_CHARACTERS = ":/?&=%#"


def encode_url(url: str) -> str:
    """Codifica espaços e acentos (p. ex. «Captura de ecrã.png»), que o urllib não aceita."""
    return urllib.parse.quote(url, safe=URL_RESERVED_CHARACTERS)


def fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(encode_url(url), headers={"User-Agent": config.CORPUS_FETCH_USER_AGENT})
    with urllib.request.urlopen(request, timeout=config.CORPUS_FETCH_TIMEOUT_SECONDS) as response:
        return response.read()
