"""Testes de comportamento offline."""

import os

import pytest

import config
from core.llm_local import LlamaCppGenerator, LLMUnavailableError, context_overflow_as_user_error


def test_config_forces_offline_mode():
    for variable_name in config.OFFLINE_ENVIRONMENT_VARIABLES:
        assert os.environ[variable_name] == config.OFFLINE_ENABLED


NETWORK_IMPORTS = ("urllib.request", "requests", "httpx", "http.client", "huggingface_hub", "socket")
# O download (só na preparação) vive em scripts/corpus/fetch_corpus.py, fora destes pacotes.
OFFLINE_PACKAGES = ("core", "rag")


def test_data_preparation_code_has_no_network_imports():
    offending = []
    for package in OFFLINE_PACKAGES:
        for path in sorted((config.ROOT / package).rglob("*.py")):
            relative_path = path.relative_to(config.ROOT).as_posix()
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
        generator.generate(messages)


class FakeLlama:
    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls.append("reset")

    def create_chat_completion(self, **request):
        self.calls.append("generate")
        return {"choices": [{"message": {"content": "ok"}}]}


def test_every_answer_starts_without_the_previous_request():
    generator = LlamaCppGenerator()
    fake_model = FakeLlama()
    generator._model = fake_model
    generator.generate([])
    generator.generate([])
    assert fake_model.calls == ["reset", "generate", "reset", "generate"]


def test_a_context_overflow_becomes_a_message_the_user_can_act_on():
    with pytest.raises(ValueError, match="demasiado longa"):
        with context_overflow_as_user_error():
            raise ValueError("Requested tokens (5000) exceed context window of 4096")


def test_other_value_errors_pass_through_unchanged():
    with pytest.raises(ValueError, match="outro erro"):
        with context_overflow_as_user_error():
            raise ValueError("outro erro")
