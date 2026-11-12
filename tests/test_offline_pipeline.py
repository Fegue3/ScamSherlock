"""Testes de comportamento offline."""

import os

import pytest

import config
from core.llm_local import GenerationSettings, LlamaCppGenerator, LLMUnavailableError


def test_config_forces_offline_mode():
    for variable_name in config.OFFLINE_ENVIRONMENT_VARIABLES:
        assert os.environ[variable_name] == config.OFFLINE_ENABLED


def test_missing_model_gives_clear_error_without_download(tmp_path):
    missing_model_path = tmp_path / "nao_existe.gguf"
    generator = LlamaCppGenerator(model_path=missing_model_path)
    messages = [{"role": "user", "content": "olá"}]

    with pytest.raises(LLMUnavailableError, match="não encontrado"):
        generator.generate(messages, GenerationSettings())
