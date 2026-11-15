"""PREPARAÇÃO (Internet + LLM local com visão): transcreve as capturas de SMS dos alertas CTT.

Os alertas CTT mostram o texto da SMS fraudulenta só em imagem. Este script descarrega cada
imagem, pede ao Qwen3.5 multimodal (local) que a transcreva e guarda o resultado em
`config.CTT_SMS_TRANSCRIPTIONS_PATH`. Imagens já transcritas são saltadas, por isso pode ser
interrompido e retomado. Correr depois de `scripts/corpus/fetch_corpus.py`.

Uso:
    python3 -m scripts.corpus.transcribe_ctt_sms
"""

import urllib.error

import config
from core.vision_local import LlamaCppImageReader
from rag.ctt_page import (
    SmsTranscription,
    find_sms_alerts,
    load_transcriptions,
    parse_transcription_answer,
    save_transcriptions,
)
from rag.extraction import read_html
from rag.sources import load_sources
from scripts.corpus.fetch_corpus import fetch_bytes

CTT_SOURCE_ID = "CTT"
TRANSCRIPTION_INSTRUCTIONS = (
    "A imagem é uma captura de ecrã. Se mostrar uma ou mais mensagens SMS, transcreve o texto de cada "
    "mensagem exatamente como aparece (sem corrigir erros nem acrescentar acentos), incluindo links. "
    "Ignora horas, datas da conversa e elementos da interface. "
    'Responde só em JSON: {"is_sms": true, "sender": "<remetente visível ou vazio>", "messages": ["..."]}. '
    'Se não for uma SMS (p. ex. um site ou um e-mail), responde {"is_sms": false, "sender": "", "messages": []}.'
)


def ctt_alert_image_urls() -> list[str]:
    ctt_source = next(source for source in load_sources() if source.source_id == CTT_SOURCE_ID)
    page = ctt_source.documents[0]
    image_urls = []
    for alert in find_sms_alerts(read_html(page.raw_path), page.url):
        image_urls.extend(alert.image_urls)
    return image_urls


def transcribe(image_url: str, reader: LlamaCppImageReader) -> SmsTranscription | None:
    try:
        image_bytes = fetch_bytes(image_url)
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"[FALHA] download {image_url}: {error}")
        return None
    transcription = parse_transcription_answer(reader.read(image_bytes, TRANSCRIPTION_INSTRUCTIONS))
    if transcription is None:
        print(f"[FALHA] resposta sem JSON válido: {image_url}")
    return transcription


def main() -> None:
    transcriptions = load_transcriptions(config.CTT_SMS_TRANSCRIPTIONS_PATH)
    pending_urls = [url for url in ctt_alert_image_urls() if url not in transcriptions]
    print(f"{len(transcriptions)} já transcritas · {len(pending_urls)} por transcrever")
    if not pending_urls:
        return

    reader = LlamaCppImageReader()
    for position, image_url in enumerate(pending_urls, start=1):
        transcription = transcribe(image_url, reader)
        if transcription is None:
            continue
        transcriptions[image_url] = transcription
        save_transcriptions(transcriptions, config.CTT_SMS_TRANSCRIPTIONS_PATH)
        label = "SMS" if transcription.is_sms else "outra imagem"
        print(f"[{position}/{len(pending_urls)}] {label}: {' | '.join(transcription.messages)[:100]}")


if __name__ == "__main__":
    main()
