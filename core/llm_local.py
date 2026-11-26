"""Inferência do LLM local diretamente no processo Python (llama-cpp-python).

Se o modelo não existir em disco, falha com uma instrução de configuração
e nunca tenta descarregá-lo.

O resto do sistema depende apenas da abstração `TextGenerator`, o que permite
trocar de motor de inferência ou usar um gerador falso nos testes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from llama_cpp import GGML_TYPE_F16, GGML_TYPE_Q8_0, Llama
from llama_cpp.llama_chat_format import Jinja2ChatFormatter

import config

ChatMessage = dict[str, str]
PartialTextCallback = Callable[[str], None]   # recebe o texto gerado até agora

FIRST_CHOICE_INDEX = 0
CHAT_TEMPLATE_METADATA_KEY = "tokenizer.chat_template"
CONTEXT_OVERFLOW_TEXT = "exceed context window"   # parte da mensagem de erro do llama-cpp-python
MISSING_TOKEN_ID = -1  # convenção do llama.cpp quando o modelo não tem esse token


class LLMUnavailableError(RuntimeError):
    """O LLM local não está instalado ou não pôde ser carregado."""


class TextGenerator(ABC):
    """Contrato de qualquer gerador de texto usado pelo ScamSherlock."""

    @abstractmethod
    def generate(self, messages: list[ChatMessage]) -> str:
        """Devolve o texto gerado para uma conversa (mensagens system/user)."""

    def generate_streaming(self, messages: list[ChatMessage], on_partial_text: PartialTextCallback,
                           seed: int | None = None) -> str:
        """Como `generate`, mas avisa `on_partial_text` à medida que o texto cresce. `seed` substitui a seed fixa
        do projeto (None: usa-a).

        Por omissão não há streaming nem acaso: o texto chega de uma vez e a seed é ignorada. Os geradores que
        sabem fazer melhor substituem este método.
        """
        generated_text = self.generate(messages)
        on_partial_text(generated_text)
        return generated_text

    def load(self) -> object:
        """Prepara o modelo (p. ex. carrega-o na GPU). Geradores sem modelo, como os dos testes, não fazem nada."""
        return None

    def unload(self) -> None:
        """Liberta a memória do modelo. Geradores sem modelo, como os dos testes, não fazem nada."""


class NonThinkingChatFormatter(Jinja2ChatFormatter):
    """Usa o template de conversa do próprio modelo com o modo de raciocínio desligado.

    Modelos como o Qwen3.5 escrevem um raciocínio longo antes da resposta se não lhes
    for passado `enable_thinking=False`. Modelos sem esse modo ignoram a variável.
    """

    def __call__(self, **template_arguments):
        return super().__call__(enable_thinking=False, **template_arguments)


class LlamaCppGenerator(TextGenerator):
    """Gerador baseado num modelo .gguf carregado com llama-cpp-python."""

    def __init__(self, model_path: Path = config.LLM_PATH,
                 settings: config.GenerationSettings = config.ANALYSIS_GENERATION):
        self._model_path = model_path
        self._settings = settings
        self._model = None

    def generate(self, messages: list[ChatMessage]) -> str:
        model = self._model_without_history()
        request = self._build_request(messages)
        with context_overflow_as_user_error():
            completion = model.create_chat_completion(**request)
        generated_text = extract_generated_text(completion)
        return generated_text

    def generate_streaming(self, messages: list[ChatMessage], on_partial_text: PartialTextCallback,
                           seed: int | None = None) -> str:
        model = self._model_without_history()
        request = self._build_request(messages, seed)
        pieces = []
        with context_overflow_as_user_error():
            for chunk in model.create_chat_completion(**request, stream=True):
                piece = extract_streamed_text(chunk)
                if not piece:
                    continue
                pieces.append(piece)
                on_partial_text("".join(pieces))
        generated_text = "".join(pieces)
        return generated_text

    def load(self) -> Llama:
        """Carrega o modelo para a GPU na primeira chamada (≈4 s) e reutiliza-o depois."""
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _model_without_history(self) -> Llama:
        """O modelo sem nada do pedido anterior: o llama-cpp reaproveitava o início igual dos dois prompts, e a mesma
        SMS podia ter outro veredicto conforme as SMS analisadas antes."""
        model = self.load()
        model.reset()
        return model

    def unload(self) -> None:
        """Liberta a memória da GPU; a próxima geração volta a carregar o modelo."""
        if self._model is None:
            return
        self._model.close()
        self._model = None

    def _load_model(self) -> Llama:
        ensure_model_file_exists(self._model_path)
        cache_type = GGML_TYPE_Q8_0 if self._settings.eight_bit_context_cache else GGML_TYPE_F16
        try:
            model = Llama(
                model_path=str(self._model_path),
                n_ctx=self._settings.context_window_tokens,
                n_batch=self._settings.batch_tokens,
                n_gpu_layers=config.LLM_GPU_LAYERS,
                flash_attn=self._settings.eight_bit_context_cache,   # o llama.cpp só guarda a cache em 8 bits assim
                type_k=cache_type,
                type_v=cache_type,
                seed=config.SEED,
                verbose=False,
            )
        except ValueError as error:   # o llama.cpp não diz porquê; o caso habitual é a GPU já estar cheia
            raise LLMUnavailableError(
                f"Não foi possível carregar o modelo {self._model_path.name}. A causa mais comum é a memória da "
                "GPU estar ocupada (por exemplo, outro ScamSherlock aberto noutro terminal): feche-o e tente de novo."
            ) from error
        model.chat_handler = build_non_thinking_chat_handler(model)
        return model

    def _build_request(self, messages: list[ChatMessage], seed: int | None = None) -> dict:
        request = {
            "messages": messages,
            "max_tokens": self._settings.max_output_tokens,
            "temperature": self._settings.temperature,
            # A seed vai em cada pedido: só ao carregar o modelo, o acaso continuava de pedido para pedido
            # e a mesma SMS dava respostas diferentes (avaliação impossível de reproduzir).
            "seed": config.SEED if seed is None else seed,
        }
        return request


class GpuModelSwitcher:
    """Só um grupo de modelos ocupa a GPU de cada vez.

    A GPU de 6 GB não leva o modelo da análise (7B) e os dois da arena ao mesmo tempo: ativar um grupo
    descarrega os modelos que não lhe pertencem antes de carregar os seus.
    """

    def __init__(self, groups: dict[str, list[TextGenerator]]):
        self._groups = groups

    def activate(self, group_name: str) -> None:
        wanted = self._groups[group_name]
        for generator in self._all_generators():
            if not any(generator is member for member in wanted):
                generator.unload()
        for generator in wanted:
            generator.load()

    def _all_generators(self) -> Iterator[TextGenerator]:
        for members in self._groups.values():
            yield from members


class TakingTurnsGenerator(TextGenerator):
    """Põe o seu modelo na GPU (e tira de lá os outros) antes de cada resposta: para modelos que não cabem juntos."""

    def __init__(self, generator: TextGenerator, take_the_gpu: Callable[[], None]):
        self._generator = generator
        self._take_the_gpu = take_the_gpu

    def generate(self, messages: list[ChatMessage]) -> str:
        self._take_the_gpu()
        generated_text = self._generator.generate(messages)
        return generated_text

    def generate_streaming(self, messages: list[ChatMessage], on_partial_text: PartialTextCallback,
                           seed: int | None = None) -> str:
        self._take_the_gpu()
        generated_text = self._generator.generate_streaming(messages, on_partial_text, seed)
        return generated_text


@contextmanager
def context_overflow_as_user_error() -> Iterator[None]:
    """Traduz o erro do llama-cpp para uma SMS com tokens a mais numa mensagem que o utilizador percebe.

    O limite de caracteres da SMS não chega quando cada carácter vale vários tokens (emojis, símbolos).
    """
    try:
        yield
    except ValueError as error:
        if CONTEXT_OVERFLOW_TEXT not in str(error):
            raise
        raise ValueError("A mensagem é demasiado longa para o modelo (por exemplo, muitos emojis ou símbolos). "
                         "Encurte-a e tente de novo.") from error


def ensure_model_file_exists(model_path: Path) -> None:
    if model_path.is_file():
        return
    raise LLMUnavailableError(
        f"Modelo não encontrado em {model_path}. "
        "Execute primeiro `python3 -m scripts.setup.download_models` (requer Internet, só na preparação)."
    )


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


def extract_streamed_text(chunk: dict) -> str:
    """O pedaço de texto de um passo do streaming (o primeiro passo só traz o papel, sem texto)."""
    choices = chunk["choices"]
    first_choice = choices[FIRST_CHOICE_INDEX]
    delta = first_choice["delta"]
    piece = delta.get("content") or ""
    return piece
