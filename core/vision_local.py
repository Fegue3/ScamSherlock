"""Leitura de imagens com o LLM local multimodal (Qwen3.5 + projetor de visão `mmproj`).

Usado só na preparação do corpus, para transcrever o texto de capturas de ecrã de SMS
publicadas nos alertas. Corre no próprio processo, como o `llm_local`.
"""

from __future__ import annotations

import base64
import io

from llama_cpp import Llama
from llama_cpp.llama_chat_format import MTMDChatHandler
from PIL import Image

import config
from core.llm_local import ensure_model_file_exists, extract_generated_text

IMAGE_FORMAT = "PNG"
IMAGE_DATA_URI_PREFIX = "data:image/png;base64,"


class NonThinkingVisionChatHandler(MTMDChatHandler):
    """Igual ao `MTMDChatHandler`, mas com o modo de raciocínio do modelo desligado."""

    def __call__(self, **request_arguments):
        return super().__call__(enable_thinking=False, **request_arguments)


def enlarge_small_image(image_bytes: bytes) -> bytes:
    """Amplia a imagem até o lado menor ter `VISION_MIN_IMAGE_SIDE_PIXELS` (as letras ficam legíveis)."""
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    scale = config.VISION_MIN_IMAGE_SIDE_PIXELS / min(image.size)
    if scale > 1:
        new_size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(new_size, Image.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format=IMAGE_FORMAT)
    return buffer.getvalue()


def to_data_uri(image_bytes: bytes) -> str:
    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    return IMAGE_DATA_URI_PREFIX + encoded_image


class LlamaCppImageReader:
    """Responde a instruções sobre uma imagem (p. ex. «transcreve a SMS»)."""

    def __init__(self, model_spec: config.LLMModelSpec = config.VISION_MODEL):
        self._model_spec = model_spec
        self._model = None

    def read(self, image_bytes: bytes, instructions: str) -> str:
        model = self._get_model()
        image_content = {"type": "image_url", "image_url": {"url": to_data_uri(enlarge_small_image(image_bytes))}}
        text_content = {"type": "text", "text": instructions}
        completion = model.create_chat_completion(
            messages=[{"role": "user", "content": [image_content, text_content]}],
            temperature=config.VISION_TEMPERATURE,
            max_tokens=config.VISION_MAX_OUTPUT_TOKENS,
        )
        return extract_generated_text(completion)

    def _get_model(self) -> Llama:
        if self._model is None:
            self._model = self._load_model()
        return self._model

    def _load_model(self) -> Llama:
        ensure_model_file_exists(self._model_spec.path)
        ensure_model_file_exists(self._model_spec.vision_projector_path)
        chat_handler = NonThinkingVisionChatHandler(
            clip_model_path=str(self._model_spec.vision_projector_path),
            use_gpu=config.VISION_ENCODE_IMAGES_ON_GPU,
            verbose=False,
        )
        return Llama(
            model_path=str(self._model_spec.path),
            chat_handler=chat_handler,
            n_ctx=config.LLM_CONTEXT_WINDOW_TOKENS,
            n_gpu_layers=config.LLM_GPU_LAYERS,
            seed=config.SEED,
            verbose=False,
        )
