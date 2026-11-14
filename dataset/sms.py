"""Transcrições das capturas CTT → `data/corpus/sms.jsonl`: as SMS reais para testar o ScamSherlock.

- Uma SMS por mensagem transcrita, com a origem (alerta CTT → imagem → posição na captura).
- Só se exclui ruído inequívoco: o texto da interface do telemóvel («Bloquear número»…).
- `is_sms` da transcrição diz só se a imagem mostrava uma SMS ou um site; não é a classe.
- `suggestion` é o que o alerta CTT indica sobre a SMS (regra simples sobre o alerta e o domínio
  do link); servirá de resposta esperada na avaliação, no fim do projeto. Não é dada ao LLM.
- O texto foi lido por um modelo de visão local e não foi conferido letra a letra.

Uso:
    python3 -m dataset.sms
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict

import config
from core.urls import Url, find_urls, links_only_to_official_domains
from core.io_utils import read_jsonl, sha256_text, short_hash, write_jsonl
from core.text_similarity import comparison_key
from rag.ctt_page import SmsTranscription, is_phone_interface_text, load_transcriptions

MESSAGE_ID_HASH_LENGTH = 10
CONVERSATION_ID_HASH_LENGTH = 8
INVISIBLE_CHARACTERS = re.compile(r"[​‌‍⁠﻿ ]")
WHITESPACE = re.compile(r"\s+")
BLANK_LINE_GAP = re.compile(r"\n[ \t]*\n")      # partes ocultadas na própria captura
ELLIPSIS_END = re.compile(r"(?:\.\.\.|…)\s*$")
URL_ONLY = re.compile(r"^\s*(?:https?://)?\S+\.\S+\s*$")


def normalize_message(text: str) -> str:
    """NFC, sem invisíveis, quebras de linha → espaço. Mantém acentos, maiúsculas e pontuação."""
    composed = unicodedata.normalize("NFC", text)
    visible = INVISIBLE_CHARACTERS.sub(" ", composed)
    single_spaced = WHITESPACE.sub(" ", visible)
    return single_spaced.strip()


def quality_flags(original: str, normalized: str) -> list[str]:
    flags = []
    if ELLIPSIS_END.search(normalized) or BLANK_LINE_GAP.search(original.strip()):
        flags.append("incomplete")
    if URL_ONLY.match(normalized):
        flags.append("url_only")
    return flags


def suggestion(urls: list[Url], alert: dict) -> dict:
    """O que o alerta CTT indica sobre a SMS: só uma regra sobre o alerta e o domínio do link."""
    if links_only_to_official_domains(urls):
        basis = ("Todos os links vão para o domínio oficial. Aparece na captura ao lado da fraudulenta; "
                 "o remetente pode ser falsificado.")
        return {"label": "legitimate", "basis": basis}
    if urls:
        basis = f"Publicada pelos CTT no alerta «{alert['title']}» ({alert['publication_date']}) e com link não oficial."
        return {"label": "fraudulent", "basis": basis}
    return {"label": None, "basis": "Publicada num alerta CTT, mas sem link: pode ser parte legítima da conversa."}


def build_message(image_url: str, position: int, raw_text: str, transcription: SmsTranscription,
                  alert: dict, conversation_size: int) -> dict:
    text = normalize_message(raw_text)
    urls = find_urls(text)
    return {
        "message_id": f"sms_{short_hash(f'{image_url}#{position}', MESSAGE_ID_HASH_LENGTH)}",
        "text": text,
        "text_original": raw_text,
        "text_hash": sha256_text(text),
        "sender": transcription.sender or None,
        "doc_id": alert["doc_id"],
        "alert_title": alert["title"],
        "alert_date": alert["publication_date"],
        "image_url": image_url,
        "conversation_id": f"conv_{short_hash(image_url, CONVERSATION_ID_HASH_LENGTH)}",
        "conversation_size": conversation_size,
        "quality_flags": quality_flags(raw_text, text),
        "urls": [asdict(url) for url in urls],
        "suggestion": suggestion(urls, alert),
        "exact_duplicate_of": None,
    }


def mark_exact_duplicates(messages: list[dict]) -> None:
    first_by_text: dict[str, str] = {}
    for message in messages:
        key = comparison_key(message["text"])
        first_id = first_by_text.setdefault(key, message["message_id"])
        if first_id != message["message_id"]:
            message["exact_duplicate_of"] = first_id


def build_sms(transcriptions: dict[str, SmsTranscription], documents: list[dict]) -> list[dict]:
    """Uma SMS por mensagem das capturas dos alertas CTT (pela ordem dos alertas)."""
    messages = []
    for alert in documents:
        for image_url in alert["image_urls"]:
            transcription = transcriptions.get(image_url)
            if transcription is None or not transcription.is_sms:
                continue
            kept = [(position, text) for position, text in enumerate(transcription.messages)
                    if text.strip() and not is_phone_interface_text(text.strip())]
            for position, raw_text in kept:
                messages.append(build_message(image_url, position, raw_text, transcription, alert, len(kept)))
    mark_exact_duplicates(messages)
    return messages


def validate_sms(messages: list[dict]) -> list[str]:
    """IDs únicos, texto presente e sem `is_sms` (que não é a classe)."""
    errors = []
    seen_ids = set()
    for message in messages:
        identifier = message["message_id"]
        if identifier in seen_ids:
            errors.append(f"{identifier}: message_id repetido")
        seen_ids.add(identifier)
        if not message["text"]:
            errors.append(f"{identifier}: texto vazio")
        if "is_sms" in message:
            errors.append(f"{identifier}: campo «is_sms» não pode estar numa SMS (não é a classe)")
    return errors


def main() -> list[dict]:
    transcriptions = load_transcriptions(config.CTT_SMS_TRANSCRIPTIONS_PATH)
    messages = build_sms(transcriptions, read_jsonl(config.CORPUS_DOCUMENTS_PATH))
    write_jsonl(messages, config.SMS_PATH)
    copies = sum(1 for message in messages if message["exact_duplicate_of"])
    print(f"SMS: {len(messages)} (cópias exatas: {copies}) · guardado em {config.SMS_PATH}")
    return messages


if __name__ == "__main__":
    main()
