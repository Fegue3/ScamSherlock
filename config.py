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
CORPUS_DIR = DATA_DIR / "corpus"        # corpus RAG (não versionado: licenças por confirmar)
MODELS_DIR = ROOT / "models"            # pesos e índices
RESULTS_DIR = ROOT / "results"          # saídas da avaliação (scripts/evaluate.py), entregues no ZIP

# --- Corpus (scripts/corpus/build_corpus.py) ---------------------------------------
SOURCES_MANIFEST_PATH = DATA_DIR / "sources_manifest.json"  # entregue no ZIP
CORPUS_RAW_DIR = CORPUS_DIR / "raw"                          # HTML/PDF descarregados (nunca alterados)
CORPUS_DOCUMENTS_PATH = CORPUS_DIR / "documents.jsonl"       # um documento limpo por linha
CHUNKS_PATH = CORPUS_DIR / "chunks.jsonl"                    # excertos que o RAG pesquisa e cita
# Conjunto de teste (scripts/evaluate.py): SMS reais transcritas à mão das capturas em ../Fotos-Scam/ (fora do git),
# as dos alertas CTT (com o alerta de origem em `source_alert`) e as recebidas em 5 telemóveis. Rótulo dado à mão;
# nomes e números dos destinatários anonimizados.
PTPT_SMS_PATH = DATA_DIR / "ptpt_sms.csv"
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

# RAG: quantos excertos o LLM recebe (um deles é sempre um conselho geral; ver rag/search.py)
RAG_TOP_K = 4

# Entrada do utilizador: SMS mais compridas não cabem no contexto do LLM junto com os excertos
SMS_MAX_CHARS = 2000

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


# Candidatos para o benchmark local. Bits por parâmetro: Q4_K_M ≈ 4,5; Q6_K ≈ 6,6.
LLM_MODELS = {
    "qwen3.5-4b": LLMModelSpec(  # 2026; 3,8 GB
        repo_id="bartowski/Qwen_Qwen3.5-4B-GGUF",
        filename="Qwen_Qwen3.5-4B-Q6_K.gguf",
    ),
    "qwen2.5-7b": LLMModelSpec(  # 2024; 4,4 GB
        repo_id="bartowski/Qwen2.5-7B-Instruct-GGUF",
        filename="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
    # Arena atacante vs. defensor: os dois modelos têm de caber juntos na GPU de 6 GB (o 7B sozinho ocupa 4,7 GB).
    "qwen2.5-3b": LLMModelSpec(  # 2024; 1,9 GB — defensor da arena
        repo_id="bartowski/Qwen2.5-3B-Instruct-GGUF",
        filename="Qwen2.5-3B-Instruct-Q4_K_M.gguf",
    ),
    "gemma3-4b-abliterated": LLMModelSpec(  # 2025; 2,5 GB — atacante: sem a «direção de recusa», escreve burlas
        repo_id="bartowski/mlabonne_gemma-3-4b-it-abliterated-GGUF",
        filename="mlabonne_gemma-3-4b-it-abliterated-Q4_K_M.gguf",
    ),
    "amalia-9b": LLMModelSpec(  # 2026; 5,1 GB — Dona Albertina: o LLM público português, treinado em pt-PT
        repo_id="duarteocarmo/AMALIA-9B-0626-DPO-GGUF",
        filename="AMALIA-9B-0626-DPO-IQ4_XS.gguf",
    ),
}
# Escolhido pela avaliação no conjunto de desenvolvimento (docs/PRD/PRD.md §5.1): com RAG, o Qwen2.5-7B aceitou 80% das
# SMS legítimas (o Qwen3.5-4B, 0%) e manteve 100% das fraudes; o 4B não distingue domínios oficiais de imitações.
DEFAULT_LLM_NAME = "qwen2.5-7b"
LLM_NAME = os.environ.get("SCAMSHERLOCK_LLM", DEFAULT_LLM_NAME)
LLM_PATH = LLM_MODELS[LLM_NAME].path

LLM_CONTEXT_WINDOW_TOKENS = 4096
LLM_MAX_OUTPUT_TOKENS = 300   # as respostas têm ~100 tokens; trava um modelo em repetição
LLM_TEMPERATURE = 0.2   # controla a aleatoriedade na escolha da palavra: queremos respostas estáveis
LLM_GPU_LAYERS = -1     # convenção do llama.cpp: todas as camadas na GPU (ignorado sem GPU)
LLM_BATCH_TOKENS = 512  # tokens do prompt lidos de cada vez (valor por omissão do llama.cpp)


@dataclass(frozen=True)
class GenerationSettings:
    """Como um modelo é carregado e como gera: cada papel (analisar, atacar) tem as suas."""

    context_window_tokens: int
    batch_tokens: int
    max_output_tokens: int
    temperature: float
    # A cache do contexto em 8 bits em vez de 16: metade da memória, quase sem diferença no texto.
    eight_bit_context_cache: bool = False


ANALYSIS_GENERATION = GenerationSettings(
    context_window_tokens=LLM_CONTEXT_WINDOW_TOKENS,
    batch_tokens=LLM_BATCH_TOKENS,
    max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
    temperature=LLM_TEMPERATURE,
)

# --- Arena: atacante (LLM abliterated) vs. defensor (ScamSherlock) -------------------------------
# O defensor da arena é o mesmo pipeline (RAG + prompt), com um LLM mais pequeno: o 7B não cabe na GPU ao lado
# do atacante. Medido numa RTX 3060 de 6 GB: atacante ≈ 3,1 GB + defensor ≈ 2,5 GB.
ARENA_ATTACKER_LLM_NAME = "gemma3-4b-abliterated"
ARENA_DEFENDER_LLM_NAME = "qwen2.5-3b"
ARENA_ATTACKER_GENERATION = GenerationSettings(
    context_window_tokens=2048,  # chega para as instruções e as últimas rondas; 4096 já não cabia na GPU
    batch_tokens=256,            # o vocabulário do Gemma (262 mil tokens) torna cada lote caro em memória
    max_output_tokens=160,       # uma SMS (≤ ARENA_SMS_MAX_CHARS) tem menos de 100 tokens
    temperature=0.9,             # o atacante deve variar o texto de ronda para ronda
)
# O atacante usa uma seed nova em cada ronda (SMS diferentes em cada duelo); o defensor mantém a SEED fixa, para dar
# sempre o mesmo veredicto à mesma SMS. Cada duelo guarda a sua seed, para poder ser repetido.
ARENA_MAX_SEED = 2**31 - 1           # o llama.cpp aceita seeds inteiras de 32 bits com sinal
ARENA_SMS_MAX_CHARS = 320            # duas SMS encadeadas; o resto do texto do atacante é cortado
ARENA_ATTACKER_MEMORY_ROUNDS = 3     # rondas anteriores que o atacante relê (o resto não cabe no contexto)
ARENA_DEFAULT_ROUNDS = 5
ARENA_MIN_ROUNDS = 1
ARENA_MAX_ROUNDS = 8


# --- Dona Albertina: um LLM faz de vítima fingida e faz perder tempo ao burlão ---------------------
# O burlão é o atacante da arena e a Albertina é o AMALIA. Não cabem juntos nos 6 GB (3,1 + 5,4 GB): cada um entra na
# GPU na sua vez (≈5 s por turno). O 3B, que cabia, saía da personagem e escrevia mau português.
BAIT_VICTIM_LLM_NAME = "amalia-9b"
BAIT_SCAMMER_GENERATION = GenerationSettings(
    context_window_tokens=3072,
    batch_tokens=256,
    max_output_tokens=120,       # uma mensagem de telemóvel (≤ BAIT_MESSAGE_MAX_CHARS)
    temperature=0.7,             # com 0,9 (a da arena) escrevia palavras que não existem
)
BAIT_VICTIM_GENERATION = GenerationSettings(
    context_window_tokens=3072,  # 4096 deixava a GPU sem folga
    batch_tokens=256,
    max_output_tokens=120,
    temperature=0.6,
    eight_bit_context_cache=True,  # com 16 bits (504 MB) não cabia com o ambiente de trabalho e o VS Code abertos
)
BAIT_MESSAGE_MAX_CHARS = 280
BAIT_REMEMBERED_MESSAGES = 16    # mensagens anteriores que cada um relê (o resto não cabe no contexto)
BAIT_REPEATED_WORDS = 4          # esta quantidade de palavras seguidas já ditas conta como repetição
BAIT_MAX_REWRITES = 2            # vezes que a Albertina reescreve uma mensagem repetida ou fora da personagem
BAIT_DEFAULT_TURNS = 7           # um turno = uma mensagem do burlão e a resposta; com 7, a escalada dele chega ao fim
BAIT_MIN_TURNS = 3
BAIT_MAX_TURNS = 12
# Para estimar o tempo que o burlão perdeu (só uma ordem de grandeza): escrever no telemóvel, 36 palavras por minuto
# (Palin et al., 2019); ler em silêncio, 238 palavras por minuto (Brysbaert, 2019).
MOBILE_TYPING_WORDS_PER_MINUTE = 36
SILENT_READING_WORDS_PER_MINUTE = 238


# --- Reprodutibilidade --------------------------------------------------------
SEED = 42  # única seed do projeto (LLM)
