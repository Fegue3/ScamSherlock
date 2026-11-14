"""Testes de comportamento offline."""

import os

import pytest

import config
from core.llm_local import GenerationSettings, LlamaCppGenerator, LLMUnavailableError


def test_config_forces_offline_mode():
    for variable_name in config.OFFLINE_ENVIRONMENT_VARIABLES:
        assert os.environ[variable_name] == config.OFFLINE_ENABLED


NETWORK_IMPORTS = ("urllib.request", "requests", "httpx", "http.client", "huggingface_hub", "socket")
# O download (só na preparação, scripts/corpus/fetch_corpus.py) está isolado neste ficheiro.
NETWORK_ALLOWED = {"rag/downloader.py"}
OFFLINE_PACKAGES = ("core", "rag", "dataset", "evaluation")


def test_data_preparation_code_has_no_network_imports():
    offending = []
    for package in OFFLINE_PACKAGES:
        for path in sorted((config.ROOT / package).rglob("*.py")):
            relative_path = path.relative_to(config.ROOT).as_posix()
            if relative_path in NETWORK_ALLOWED:
                continue
            source = path.read_text(encoding="utf-8")
            for module_name in NETWORK_IMPORTS:
                if f"import {module_name}" in source or f"from {module_name} import" in source:
                    offending.append(f"{relative_path}: {module_name}")
    assert offending == []


def test_missing_model_gives_clear_error_without_download(tmp_path):
    missing_model_path = tmp_path / "nao_existe.gguf"
    generator = LlamaCppGenerator(model_path=missing_model_path)
    messages = [{"role": "user", "content": "olá"}]

    with pytest.raises(LLMUnavailableError, match="não encontrado"):
        generator.generate(messages, GenerationSettings())
