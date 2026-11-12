"""Configuração central: caminhos locais e parâmetros.

Todos os valores numéricos do projeto vivem aqui, com o seu nome e a sua explicação.
Importar este módulo ativa o modo offline das bibliotecas Hugging Face.
"""

import os
from dataclasses import dataclass
from pathlib import Path

# --- Modo offline ---------------------------------------
OFFLINE_ENVIRONMENT_VARIABLES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
OFFLINE_ENABLED = "1"

for variable_name in OFFLINE_ENVIRONMENT_VARIABLES:
    os.environ.setdefault(variable_name, OFFLINE_ENABLED)

# --- Caminhos ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # dados descarregados
PROCESSED_DIR = DATA_DIR / "processed"  # splits gerados
CORPUS_DIR = DATA_DIR / "corpus"        # documentos RAG
MODELS_DIR = ROOT / "models"            # pesos e índices
RESULTS_DIR = ROOT / "evaluation" / "results"

# --- LLM local (llama-cpp-python, inferência no próprio processo) ----------
LLM_DIR = MODELS_DIR / "llm"


@dataclass(frozen=True)
class LLMModelSpec:
    """Identifica um modelo .gguf: de onde vem (preparação) e onde fica em disco."""

    repo_id: str
    filename: str

    @property
    def path(self) -> Path:
        return LLM_DIR / self.filename


# Candidatos para o benchmark local. Q4_K_M ≈ 4,5 bits por parâmetro.
LLM_MODELS = {
    "qwen2.5-3b": LLMModelSpec(
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        filename="qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
    "qwen2.5-7b": LLMModelSpec(
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
}
DEFAULT_LLM_NAME = "qwen2.5-7b"
LLM_NAME = os.environ.get("SCAMSHERLOCK_LLM", DEFAULT_LLM_NAME)
LLM_PATH = LLM_MODELS[LLM_NAME].path

LLM_CONTEXT_WINDOW_TOKENS = 4096
LLM_MAX_OUTPUT_TOKENS = 512
LLM_TEMPERATURE = 0.2   # controla a aleatoriedade na escolha da palavra: queremos respostas estáveis
LLM_GPU_LAYERS = -1     # convenção do llama.cpp: todas as camadas na GPU (ignorado sem GPU)

# --- Reprodutibilidade --------------------------------------------------------
SEED = 42  # única seed do projeto: LLM, splits e classificador

# --- Entrada do user----------------------------------------------------------
SMS_MIN_CHARS = 1
SMS_MAX_CHARS = 2000
