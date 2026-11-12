"""Página de alertas de phishing dos CTT e transcrições das suas capturas de SMS.

Cada alerta é um `<dd>` com um cabeçalho «DD/MM/AAAA - Título» e um `div.content` com o texto
e as imagens (capturas da SMS e do site falso). Só interessam os alertas sobre SMS.

O texto das SMS só existe nas imagens; `scripts/corpus/transcribe_ctt_sms.py` transcreve-as para
`config.CTT_SMS_TRANSCRIPTIONS_PATH` no formato `{url_da_imagem: SmsTranscription}`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from rag.text_utils import clean_text

ALERT_HEADER = re.compile(r"^(?P<day>\d{1,2})/(?P<month>\d{2})/(?P<year>\d{4})\s*[-–]\s*(?P<title>.+)$")
SMS_MARKER = "SMS"
DAY_DIGITS = 2

# As capturas mostram por vezes SMS legítimas dos CTT na mesma conversa que a falsa (o remetente
# é falsificado). Uma mensagem cujos links vão todos para o domínio oficial é legítima.
OFFICIAL_CTT_DOMAIN = "ctt.pt"
LINK_HOST = re.compile(r"(?:https?://)?(?:www\.)?([a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,})(?=[/\s]|$)", re.IGNORECASE)
# Texto da aplicação de mensagens que o modelo às vezes transcreve como se fosse uma SMS.
PHONE_INTERFACE_TEXTS = ("Bloquear número", "Esta mensagem é de um número não guardado")


@dataclass(frozen=True)
class CttAlert:
    title: str
    publication_date: str
    text: str
    image_urls: tuple[str, ...]


@dataclass(frozen=True)
class SmsTranscription:
    """O que o modelo de visão leu numa imagem. `is_sms` é falso para capturas de sites."""

    is_sms: bool
    sender: str
    messages: tuple[str, ...]


def parse_alert(alert_element, page_url: str) -> CttAlert | None:
    """Devolve o alerta se for sobre SMS; caso contrário, None."""
    header = alert_element.find("a")
    body = alert_element.find("div", class_="content")
    if header is None or body is None:
        return None
    match = ALERT_HEADER.match(clean_text(header.get_text()))
    if match is None or SMS_MARKER not in match["title"]:
        return None

    day = match["day"].zfill(DAY_DIGITS)
    image_urls = tuple(urljoin(page_url, image["src"]) for image in body.find_all("img") if image.get("src"))
    return CttAlert(
        title=clean_text(match["title"]),
        publication_date=f"{match['year']}-{match['month']}-{day}",
        text=clean_text(body.get_text(" ")),
        image_urls=image_urls,
    )


def find_sms_alerts(soup: BeautifulSoup, page_url: str) -> list[CttAlert]:
    alerts = []
    for alert_element in soup.find_all("dd"):
        alert = parse_alert(alert_element, page_url)
        if alert is not None:
            alerts.append(alert)
    return alerts


def link_hosts(message: str) -> list[str]:
    hosts = LINK_HOST.findall(message)
    return [host.lower() for host in hosts]


def is_official_host(host: str) -> bool:
    return host == OFFICIAL_CTT_DOMAIN or host.endswith("." + OFFICIAL_CTT_DOMAIN)


def is_legitimate_ctt_message(message: str) -> bool:
    """Tem links e todos vão para ctt.pt (p. ex. «Saiba mais em ctt.pt/t/DS…PT»)."""
    hosts = link_hosts(message)
    if not hosts:
        return False
    return all(is_official_host(host) for host in hosts)


def is_phone_interface_text(message: str) -> bool:
    return any(message.startswith(interface_text) for interface_text in PHONE_INTERFACE_TEXTS)


def parse_transcription_answer(answer: str) -> SmsTranscription | None:
    """Lê o JSON da resposta do modelo de visão (às vezes vem dentro de ```json ... ```)."""
    json_start = answer.find("{")
    json_end = answer.rfind("}") + 1
    try:
        data = json.loads(answer[json_start:json_end])
    except json.JSONDecodeError:
        return None
    return SmsTranscription(bool(data.get("is_sms")), data.get("sender", ""), tuple(data.get("messages", [])))


def load_transcriptions(path: Path) -> dict[str, SmsTranscription]:
    """Transcrições guardadas; vazio se ainda não existirem (a ingestão funciona sem elas)."""
    if not path.is_file():
        return {}
    stored = json.loads(path.read_text(encoding="utf-8"))
    transcriptions = {}
    for image_url, data in stored.items():
        transcriptions[image_url] = SmsTranscription(data["is_sms"], data["sender"], tuple(data["messages"]))
    return transcriptions


def save_transcriptions(transcriptions: dict[str, SmsTranscription], path: Path) -> None:
    serializable = {image_url: asdict(transcription) for image_url, transcription in transcriptions.items()}
    path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
