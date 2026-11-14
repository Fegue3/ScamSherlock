"""Links numa SMS e se apontam para o domínio oficial de uma instituição (offline, determinístico).

Serve só para a resposta esperada das SMS de teste (`dataset/sms.py`): uma SMS da captura
CTT cujos links vão todos para o domínio oficial é a parte legítima da conversa.
Nunca acede aos URLs: só os lê como texto. Um link para o domínio oficial NÃO prova que a
mensagem é legítima (o remetente pode ser falsificado).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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
URL_TRAILING_PUNCTUATION = ".,;:!?)]}'\""
# «https://www.ctt.pt:443/t?x=1» → «www.ctt.pt»: o domínio, sem esquema, porta, caminho nem parâmetros
URL_HOST = re.compile(r"^(?:https?://)?([^/?#:\s]+)", re.IGNORECASE)
WWW_PREFIX = "www."

# Instituição → domínios oficiais (lista curada a partir dos sites das próprias instituições).
OFFICIAL_DOMAINS = {
    "CTT": ("ctt.pt",),
    "DHL": ("dhl.com", "dhl.pt"),
    "Autoridade Tributária": ("portaldasfinancas.gov.pt",),
    "Segurança Social": ("seg-social.pt",),
    "SNS": ("sns.gov.pt", "sns24.gov.pt"),
    "gov.pt / Autenticação.gov": ("gov.pt",),
    "Caixa Geral de Depósitos": ("cgd.pt",),
    "Millennium bcp": ("millenniumbcp.pt",),
    "MB WAY": ("mbway.pt",),
    "Montepio": ("montepio.pt",),
    "Banco de Portugal": ("bportugal.pt",),
    "Via Verde": ("viaverde.pt",),
    "EDP": ("edp.pt",),
    "TAP": ("flytap.com",),
    "Amazon": ("amazon.com", "amazon.es"),
}


@dataclass
class Url:
    raw: str
    host: str
    official_for: str | None


def strip_url_punctuation(url: str) -> str:
    return url.rstrip(URL_TRAILING_PUNCTUATION)


def url_host(url: str) -> str:
    """«https://www.ctt.pt:443/t/DS1PT?x=1» → «ctt.pt»; «ctt-taxas.com/pagar» → «ctt-taxas.com»."""
    match = URL_HOST.match(url)
    host = match.group(1).lower() if match else ""
    if host.startswith(WWW_PREFIX):
        host = host[len(WWW_PREFIX):]
    return host


def host_matches(host: str, domain: str) -> bool:
    """O domínio ou um subdomínio dele: «www2.ctt.pt» → sim; «ctt.pt-u.shop» e «falsoctt.pt» → não."""
    return host == domain or host.endswith("." + domain)


def official_institution(host: str) -> str | None:
    for name, domains in OFFICIAL_DOMAINS.items():
        if any(host_matches(host, domain) for domain in domains):
            return name
    return None


def find_raw_urls(text: str) -> list[str]:
    """Links por ordem; em «https://ctt.pt-u.shop/x» o domínio sem «http» não é apanhado outra vez."""
    found: list[tuple[int, str]] = []
    occupied: list[tuple[int, int]] = []
    for pattern in (SCHEME_OR_WWW_URL, BARE_DOMAIN_URL):
        for match in pattern.finditer(text):
            overlaps = any(start < match.end() and match.start() < end for start, end in occupied)
            if overlaps:
                continue
            occupied.append((match.start(), match.end()))
            found.append((match.start(), strip_url_punctuation(match.group())))
    raw_urls = [raw for _, raw in sorted(found)]
    return raw_urls


def find_urls(text: str) -> list[Url]:
    urls = []
    for raw in find_raw_urls(text):
        host = url_host(raw)
        if not host or "." not in host:
            continue
        urls.append(Url(raw=raw, host=host, official_for=official_institution(host)))
    return urls


def links_only_to_official_domains(urls: list[Url]) -> bool:
    has_links = bool(urls)
    all_official = all(url.official_for for url in urls)
    return has_links and all_official
