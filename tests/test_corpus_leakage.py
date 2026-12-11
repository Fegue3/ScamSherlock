"""O corpus do RAG não pode conter as SMS de teste: se contivesse, a pesquisa encontrava a própria resposta."""

import csv
import re

import pytest

import config
from core.io_utils import read_jsonl
from rag.search import fold_accents

WORD = re.compile(r"\w+")
# 8 palavras seguidas iguais já não acontecem por acaso entre um alerta e uma SMS; frases feitas curtas
# («não partilhe este código com ninguém») sim, e não são fuga.
SHARED_WORDS_FOR_LEAK = 8


def word_ngrams(text: str, size: int) -> set[tuple[str, ...]]:
    words = WORD.findall(fold_accents(text.casefold()))
    ngrams = {tuple(words[start:start + size]) for start in range(len(words) - size + 1)}
    return ngrams


@pytest.mark.skipif(not config.CHUNKS_PATH.is_file() or not config.PTPT_SMS_PATH.is_file(),
                    reason="corpus ou SMS de teste em falta")
def test_no_test_sms_is_copied_into_the_corpus():
    corpus_ngrams = set()
    for chunk in read_jsonl(config.CHUNKS_PATH):
        corpus_ngrams |= word_ngrams(chunk["text"], SHARED_WORDS_FOR_LEAK)
    with config.PTPT_SMS_PATH.open(encoding="utf-8") as file:
        messages = list(csv.DictReader(file))
    leaked = [message["message_id"] for message in messages
              if word_ngrams(message["text"], SHARED_WORDS_FOR_LEAK) & corpus_ngrams]
    assert leaked == []
