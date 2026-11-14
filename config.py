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
CORPUS_DIR = DATA_DIR / "corpus"        # corpus RAG e SMS (não versionado: licenças por confirmar)
MODELS_DIR = ROOT / "models"            # pesos e índices
RESULTS_DIR = ROOT / "evaluation" / "results"

# --- Corpus (scripts/corpus/build_corpus.py) ---------------------------------------
SOURCES_MANIFEST_PATH = DATA_DIR / "sources_manifest.json"  # entregue no ZIP
CORPUS_RAW_DIR = CORPUS_DIR / "raw"                          # HTML/PDF descarregados (nunca alterados)
CTT_SMS_TRANSCRIPTIONS_PATH = CORPUS_DIR / "ctt_sms_transcriptions.json"  # texto das capturas de SMS
CORPUS_DOCUMENTS_PATH = CORPUS_DIR / "documents.jsonl"       # um documento limpo por linha
CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"                    # excertos que o RAG pesquisa e cita
SMS_PATH = CORPUS_DIR / "sms.jsonl"                          # SMS reais de teste (sem classe)
CORPUS_FETCH_TIMEOUT_SECONDS = 30
CORPUS_FETCH_USER_AGENT = "ScamSherlock-corpus-fetch/1.0 (projeto academico)"

# Limpeza dos PDF: uma linha na margem presente em ≥50% das páginas é cabeçalho/rodapé
PDF_REPEATED_LINE_PAGE_RATIO = 0.5
PDF_MIN_PAGES_FOR_REPEATED_LINES = 2

# Dois alertas com ≥70% das palavras em comum (Jaccard) são o mesmo alerta reformulado.
# Valor escolhido a olhar para os alertas CTT: junta reformulações e mantém temas distintos.
NEAR_DUPLICATE_SIMILARITY = 0.7

# Chunking (em caracteres; ~5,5 caracteres por palavra em português)
CHUNK_TARGET_CHARS = 900           # tamanho a que se tenta chegar juntando parágrafos/frases
CHUNK_MAX_CHARS = 1400             # nunca ultrapassado, exceto se uma única palavra for maior
CHUNK_OVERLAP_CHARS = 200          # frases finais repetidas no início do chunk seguinte (≤ este valor)
CHUNK_MIN_CHARS = 40               # chunks mais pequenos juntam-se ao anterior

# Pesquisa (BM25: valores clássicos de Robertson)
BM25_K1 = 1.5
BM25_B = 0.75

# --- LLM local (llama-cpp-python, inferência no próprio processo) ----------
LLM_DIR = MODELS_DIR / "llm"


@dataclass(frozen=True)
class LLMModelSpec:
    """Identifica um modelo .gguf: de onde vem (preparação) e onde fica em disco.

    `vision_projector_filename` é o ficheiro `mmproj` que dá visão ao modelo (opcional).
    """

    repo_id: str
    filename: str
    vision_projector_filename: str | None = None

    @property
    def path(self) -> Path:
        return LLM_DIR / self.filename

    @property
    def vision_projector_path(self) -> Path | None:
        if self.vision_projector_filename is None:
            return None
        return LLM_DIR / self.vision_projector_filename


# Candidatos para o benchmark local. Bits por parâmetro: Q4_K_M ≈ 4,5; Q6_K ≈ 6,6.
LLM_MODELS = {
    "qwen3.5-4b": LLMModelSpec(  # 2026; 3,8 GB + 0,7 GB de visão
        repo_id="bartowski/Qwen_Qwen3.5-4B-GGUF",
        filename="Qwen_Qwen3.5-4B-Q6_K.gguf",
        vision_projector_filename="mmproj-Qwen_Qwen3.5-4B-f16.gguf",
    ),
    "qwen2.5-7b": LLMModelSpec(  # 2024; 4,4 GB
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
}
DEFAULT_LLM_NAME = "qwen3.5-4b"
LLM_NAME = os.environ.get("SCAMSHERLOCK_LLM", DEFAULT_LLM_NAME)
LLM_PATH = LLM_MODELS[LLM_NAME].path

LLM_CONTEXT_WINDOW_TOKENS = 4096
LLM_MAX_OUTPUT_TOKENS = 512
LLM_TEMPERATURE = 0.2   # controla a aleatoriedade na escolha da palavra: queremos respostas estáveis
LLM_GPU_LAYERS = -1     # convenção do llama.cpp: todas as camadas na GPU (ignorado sem GPU)

# --- Visão (só na preparação do corpus: ler o texto de capturas de SMS) -----------
VISION_MODEL = LLM_MODELS["qwen3.5-4b"]   # o único candidato com projetor de visão
VISION_ENCODE_IMAGES_ON_GPU = False  # na GPU o llama.cpp dá segmentation fault ao codificar a imagem
VISION_MIN_IMAGE_SIDE_PIXELS = 600   # capturas mais pequenas são ampliadas; abaixo disto o modelo erra letras
VISION_MAX_OUTPUT_TOKENS = 400
VISION_TEMPERATURE = 0.0             # transcrição: sem aleatoriedade

# --- Reprodutibilidade --------------------------------------------------------
SEED = 42  # única seed do projeto (LLM)

# --- Entrada do user----------------------------------------------------------
SMS_MIN_CHARS = 1
SMS_MAX_CHARS = 2000
