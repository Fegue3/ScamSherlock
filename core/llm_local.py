"""Inferência do LLM local diretamente no processo Python (llama-cpp-python).

Se o modelo não existir em disco, falha com uma instrução de configuração
e nunca tenta descarregá-lo.

O resto do sistema depende apenas da abstração `TextGenerator`, o que permite
trocar de motor de inferência ou usar um gerador falso nos testes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from llama_cpp import Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

import config

ChatMessage = dict[str, str]

FIRST_CHOICE_INDEX = 0
JSON_RESPONSE_FORMAT = {"type": "json_object"}
CHAT_TEMPLATE_METADATA_KEY = "tokenizer.chat_template"
MISSING_TOKEN_ID = -1  # convenção do llama.cpp quando o modelo não tem esse token


class LLMUnavailableError(RuntimeError):
    """O LLM local não está instalado ou não pôde ser carregado."""


@dataclass(frozen=True)
class GenerationSettings:
    max_tokens: int = config.LLM_MAX_OUTPUT_TOKENS
    temperature: float = config.LLM_TEMPERATURE
    json_output: bool = False


class TextGenerator(ABC):
    """Contrato de qualquer gerador de texto usado pelo ScamSherlock."""

    @abstractmethod
    def generate(self, messages: list[ChatMessage], settings: GenerationSettings) -> str:
        """Devolve o texto gerado para uma conversa (mensagens system/user)."""


class NonThinkingChatFormatter(Jinja2ChatFormatter):
    """Usa o template de conversa do próprio modelo com o modo de raciocínio desligado.

    Modelos como o Qwen3.5 escrevem um raciocínio longo antes da resposta se não lhes
    for passado `enable_thinking=False`. Modelos sem esse modo ignoram a variável.
    """

    def __call__(self, **template_arguments):
        return super().__call__(enable_thinking=False, **template_arguments)


class LlamaCppGenerator(TextGenerator):
    """Gerador baseado num modelo .gguf carregado com llama-cpp-python."""

    def __init__(self, model_path: Path = config.LLM_PATH):
        self._model_path = model_path
        self._model = None

    def generate(self, messages: list[ChatMessage], settings: GenerationSettings) -> str:
        model = self._get_model()
        request = self._build_request(messages, settings)
        completion = model.create_chat_completion(**request)
        generated_text = extract_generated_text(completion)
        return generated_text

    def tokenize(self, text: str) -> list[int]:
        model = self._get_model()
        text_bytes = text.encode("utf-8")
        tokens = model.tokenize(text_bytes, add_bos=False)
        return tokens

    def _get_model(self) -> Llama:
        """Carrega o modelo só na primeira utilização (é lento e ocupa memória)."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self) -> Llama:
        self._ensure_model_file_exists()
        model = Llama(
            model_path=str(self._model_path),
            n_ctx=config.LLM_CONTEXT_WINDOW_TOKENS,
            n_gpu_layers=config.LLM_GPU_LAYERS,
            seed=config.SEED,
            verbose=False,
        )
        model.chat_handler = build_non_thinking_chat_handler(model)
        return model

    def _ensure_model_file_exists(self) -> None:
        if self._model_path.is_file():
            return
        raise LLMUnavailableError(
            f"Modelo LLM não encontrado em {self._model_path}. "
            "Execute primeiro `python3 scripts/download_models.py` (requer Internet, só na preparação)."
        )

    @staticmethod
    def _build_request(messages: list[ChatMessage], settings: GenerationSettings) -> dict:
        request = {
            "messages": messages,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
        }
        if settings.json_output:
            request["response_format"] = JSON_RESPONSE_FORMAT
        return request


def token_text(model: Llama, token_id: int) -> str:
    if token_id == MISSING_TOKEN_ID:
        return ""
    token_bytes = model.detokenize([token_id], special=True)
    return token_bytes.decode("utf-8")


def build_non_thinking_chat_handler(model: Llama):
    template = model.metadata[CHAT_TEMPLATE_METADATA_KEY]
    end_of_sequence_id = model.token_eos()
    formatter = NonThinkingChatFormatter(
        template=template,
        eos_token=token_text(model, end_of_sequence_id),
        bos_token=token_text(model, model.token_bos()),
        stop_token_ids=[end_of_sequence_id],
    )
    return formatter.to_chat_handler()


def extract_generated_text(completion: dict) -> str:
    choices = completion["choices"]
    first_choice = choices[FIRST_CHOICE_INDEX]
    message = first_choice["message"]
    return message["content"]
