"""Links numa SMS e o seu domínio (offline, determinístico): o prompt dá ao LLM os domínios dos links.

Nunca acede aos URLs: só os lê como texto.
"""

from __future__ import annotations

import re

# «https://ctt.pt-u.shop/x» ou «www.ctt.pt»: link com «http(s)://» ou «www.»
SCHEME_OR_WWW_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"«»]+", re.IGNORECASE)
# «ctt-taxas.com/pagar»: domínio sem «http», só com TLD conhecido (não apanha «Autenticacao.gov» nem «a@ctt.pt»)
KNOWN_TLDS = (
    "pt", "com", "net", "org", "info", "biz", "co", "me", "io", "eu", "es", "br", "mz", "uk", "de", "fr",
    "online", "shop", "store", "site", "top", "xyz", "work", "cyou", "qpon", "live", "app", "icu", "club",
    "vip", "cc", "ae", "ly", "gd", "run", "in", "at", "tk", "ml", "ga", "cf", "gq", "link", "click", "help",
)
BARE_DOMAIN_URL = re.compile(
    r"(?<![@\w.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:" + "|".join(KNOWN_TLDS) + r")\b(?:/[^\s<>\"«»]*)?",
    re.IGNORECASE,
)
# «ctt-taxa.cfd/pt»: domínio sem «http» com uma terminação fora da lista, mas seguido de um caminho («/»).
# As terminações (TLD) têm entre 2 e 24 letras; o caminho evita apanhar «Autenticacao.gov» ou «S.A.».
MIN_TLD_LETTERS = 2
MAX_TLD_LETTERS = 24
DOMAIN_WITH_PATH_URL = re.compile(
    r"(?<![@\w.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{%d,%d}/[^\s<>\"«»]*" % (MIN_TLD_LETTERS, MAX_TLD_LETTERS),
    re.IGNORECASE,
)
URL_TRAILING_PUNCTUATION = ".,;:!?)]}'\""
# «https://www.ctt.pt:443/t?x=1» → «www.ctt.pt»: o domínio, sem esquema, porta, caminho nem parâmetros
URL_HOST = re.compile(r"^(?:https?://)?([^/?#:\s]+)", re.IGNORECASE)
WWW_PREFIX = "www."


def strip_url_punctuation(url: str) -> str:
    return url.rstrip(URL_TRAILING_PUNCTUATION)


def url_host(url: str) -> str:
    """«https://www.ctt.pt:443/t/DS1PT?x=1» → «ctt.pt»; «ctt-taxas.com/pagar» → «ctt-taxas.com»."""
    match = URL_HOST.match(url)
    host = match.group(1).lower() if match else ""
    if host.startswith(WWW_PREFIX):
        host = host[len(WWW_PREFIX):]
    return host


def find_raw_urls(text: str) -> list[str]:
    """Links por ordem; em «https://ctt.pt-u.shop/x» o domínio sem «http» não é apanhado outra vez."""
    found: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []
    for pattern in (SCHEME_OR_WWW_URL, BARE_DOMAIN_URL, DOMAIN_WITH_PATH_URL):
        for match in pattern.finditer(text):
            overlaps = any(start < match.end() and match.start() < end for start, end in occupied)
            if overlaps:
                continue
            occupied.append((match.start(), match.end()))
            found.append((match.start(), strip_url_punctuation(match.group())))
    raw_urls = [raw for _, raw in sorted(found)]
    return raw_urls
