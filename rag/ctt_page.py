"""Página de alertas de phishing dos CTT e transcrições das suas capturas de SMS.

Cada alerta é um `<dd>` com um cabeçalho «DD/MM/AAAA - Título» e um `div.content` com o texto
e as imagens (capturas da SMS e do site falso). Só interessam os alertas sobre SMS. No topo da
página há uma secção de conselhos gerais.

O texto das SMS só existe nas imagens; `scripts/corpus/transcribe_ctt_sms.py` transcreve-as para
`config.CTT_SMS_TRANSCRIPTIONS_PATH` no formato `{url_da_imagem: SmsTranscription}`.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

ALERT_HEADER = re.compile(r"^(?P<day>\d{1,2})/(?P<month>\d{2})/(?P<year>\d{4})\s*[-–]\s*(?P<title>.+)$")
SMS_MARKER = "SMS"
DAY_DIGITS = 2
GENERAL_ADVICE_HEADING = "Características de uma comunicação fraudulenta"
GENERAL_ADVICE_TITLE = "Alertas de phishing CTT: características de uma comunicação fraudulenta e como proceder"
# Texto da aplicação de mensagens que o modelo de visão às vezes transcreve como se fosse uma SMS.
PHONE_INTERFACE_TEXTS = ("Bloquear número", "Esta mensagem é de um número não guardado")


@dataclass(frozen=True)
class CttAlert:
    title: str
    publication_date: str
    body: Tag
    image_urls: tuple[str, ...]


@dataclass(frozen=True)
class SmsTranscription:
    """O que o modelo de visão leu numa imagem. `is_sms` é falso para capturas de sites (não é rótulo de fraude)."""

    is_sms: bool
    sender: str
    messages: tuple[str, ...]


def single_line(text: str) -> str:
    words = text.split()
    return " ".join(words)


def parse_alert(alert_element: Tag, page_url: str) -> CttAlert | None:
    """Devolve o alerta se for sobre SMS; caso contrário, None."""
    header = alert_element.find("a")
    body = alert_element.find("div", class_="content")
    if header is None or body is None:
        return None
    match = ALERT_HEADER.match(single_line(header.get_text()))
    if match is None or SMS_MARKER not in match["title"]:
        return None
    day = match["day"].zfill(DAY_DIGITS)
    image_urls = tuple(urljoin(page_url, image["src"]) for image in body.find_all("img") if image.get("src"))
    return CttAlert(
        title=single_line(match["title"]),
        publication_date=f"{match['year']}-{match['month']}-{day}",
        body=body,
        image_urls=image_urls,
    )


def find_sms_alerts(soup: BeautifulSoup, page_url: str) -> list[CttAlert]:
    alerts = []
    for alert_element in soup.find_all("dd"):
        alert = parse_alert(alert_element, page_url)
        if alert is not None:
            alerts.append(alert)
    return alerts


def find_general_advice(soup: BeautifulSoup) -> Tag:
    heading = soup.find("h3", string=GENERAL_ADVICE_HEADING)
    return heading.find_parent("div", class_="content")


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
    """Transcrições guardadas; vazio se ainda não existirem (o corpus constrói-se sem elas)."""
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
