"""Testes de comportamento offline."""

import os
import socket

import pytest

import config
from core import network_guard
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


def test_network_is_refused_after_blocking(monkeypatch):
    # block_network() altera o módulo socket para todo o processo. Registar aqui os valores
    # originais faz o monkeypatch repô-los no fim, para não bloquear a rede nos outros testes.
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(socket, "create_connection", socket.create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", socket.getaddrinfo)

    network_guard.block_network()

    with pytest.raises(network_guard.NetworkAccessBlockedError):
        socket.create_connection(("example.org", 80))
