"""Leitura/escrita de JSONL e hashes. As saídas são reescritas por inteiro (correr duas vezes não duplica)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256_text(text: str) -> str:
    """Impressão digital de um texto (para registar exatamente que dados foram usados)."""
    digest = hashlib.sha256(text.encode("utf-8"))
    return digest.hexdigest()


def short_hash(text: str, length: int) -> str:
    """Prefixo de SHA-1, usado só para identificadores estáveis (não para segurança)."""
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return digest[:length]


def read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    return records


def write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) + "\n" for record in records]
    path.write_text("".join(lines), encoding="utf-8")
