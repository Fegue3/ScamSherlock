"""Página de alertas de phishing dos CTT.

Cada alerta é um `<dd>` com um cabeçalho «DD/MM/AAAA - Título» e um `div.content` com o texto
e as imagens (capturas da SMS e do site falso). Só interessam os alertas sobre SMS. No topo da
página há uma secção de conselhos gerais.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag

ALERT_HEADER = re.compile(r"^(?P<day>\d{1,2})/(?P<month>\d{2})/(?P<year>\d{4})\s*[-–]\s*(?P<title>.+)$")
SMS_MARKER = "SMS"
DAY_DIGITS = 2
GENERAL_ADVICE_HEADING = "Características de uma comunicação fraudulenta"
GENERAL_ADVICE_TITLE = "Alertas de phishing CTT: características de uma comunicação fraudulenta e como proceder"


@dataclass(frozen=True)
class CttAlert:
    title: str
    publication_date: str
    body: Tag
    image_urls: tuple[str, ...]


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


def find_general_advice(soup: BeautifulSoup) -> Tag | None:
    """Secção de conselhos gerais; None se o título mudou no site."""
    heading = soup.find("h3", string=GENERAL_ADVICE_HEADING)
    if heading is None:
        return None
    return heading.find_parent("div", class_="content")
