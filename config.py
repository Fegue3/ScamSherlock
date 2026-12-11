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
# Conjunto de teste (scripts/evaluate.py): SMS reais, transcritas por um LLM (Claude) das capturas em ../Fotos-Scam/
# (fora do git): as dos alertas CTT (com o alerta de origem em `source_alert`) e as recebidas em 5 telemóveis. O rótulo
# de cada SMS (fraude, legítima…) foi dado à mão pelo autor, nunca pelo LLM;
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

# RAG: como se pesquisa (rag/search.py). «hybrid» junta os rankings do TF-IDF e dos embeddings; os outros dois usam
# só um deles (para comparar na avaliação).
RETRIEVAL_MODES = ("hybrid", "tfidf", "embeddings")
DEFAULT_RETRIEVAL_MODE = "hybrid"
RETRIEVAL_MODE = os.environ.get("SCAMSHERLOCK_RETRIEVAL", DEFAULT_RETRIEVAL_MODE)
# Reciprocal Rank Fusion: cada chunk soma 1/(RRF_K + posição) em cada ranking. 60 é o valor do artigo original
# (Cormack et al., 2009): atenua a diferença entre o 1.º e o 5.º lugar, para nenhum dos dois rankings mandar sozinho.
RRF_K = 60

# RAG: quantos excertos o LLM recebe (um deles é sempre um conselho geral; ver rag/search.py)
RAG_TOP_K = 4

# Entrada do utilizador: SMS mais compridas não cabem no contexto do LLM junto com os excertos
SMS_MAX_CHARS = 2000

# --- LLM local (llama-cpp-python, inferência no próprio processo) ----------
LLM_DIR = MODELS_DIR / "llm"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"


@dataclass(frozen=True)
class LLMModelSpec:
    """Identifica um modelo .gguf: de onde vem (preparação) e onde fica em disco."""

    repo_id: str
    filename: str
    directory: Path = LLM_DIR

    @property
    def path(self) -> Path:
        return self.directory / self.filename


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
}
# --- Base de dados vetorial (a parte «R» do RAG; rag/search.py) -----------------------------
# Cada chunk vira um vetor do bge-m3 (multilingue, 1024 dimensões) guardado no Chroma, local e em disco. A pesquisa é
# semântica: «a sua encomenda aguarda pagamento» encontra o alerta sobre taxas de envio sem partilhar palavras com ele.
EMBEDDING_MODEL_NAME = "bge-m3"
EMBEDDING_MODEL = LLMModelSpec(  # 2024; 0,6 GB
    repo_id="gpustack/bge-m3-GGUF",
    filename="bge-m3-Q8_0.gguf",
    directory=EMBEDDINGS_DIR,
)
# Corre no CPU: o 7B ocupa quase toda a GPU de 6 GB, e um vetor por SMS demora uma fração de segundo.
EMBEDDING_GPU_LAYERS = 0
# O chunk mais comprido (CHUNK_MAX_CHARS) e a SMS mais comprida (SMS_MAX_CHARS) ficam abaixo de 1024 tokens. O lote é
# do mesmo tamanho porque o bge-m3 tem de ler cada texto inteiro de uma vez.
EMBEDDING_CONTEXT_TOKENS = 1024
VECTOR_DB_DIR = MODELS_DIR / "vector_db"   # construído na 1.ª utilização (ou pelo run.sh); fora do git
VECTOR_DB_COLLECTION_PREFIX = "chunks"     # + impressão digital dos chunks e do modelo: muda quando um deles muda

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
# do atacante. Os dois juntos têm de deixar folga para o ambiente de trabalho (≈0,7 GB com o browser e o VS Code), numa
# GPU de 6 GB que só deixa usar 5,8 GB. Medido numa RTX 3060: atacante 2,6 GB + defensor 2,1 GB (antes, com lotes de
# 256/512 e cache em 16 bits, 3,0 + 2,3 GB, e o defensor às vezes já não cabia).
ARENA_ATTACKER_LLM_NAME = "gemma3-4b-abliterated"
ARENA_DEFENDER_LLM_NAME = "qwen2.5-3b"
ARENA_ATTACKER_GENERATION = GenerationSettings(
    context_window_tokens=2048,  # chega para as instruções e as últimas rondas; 4096 já não cabia na GPU
    batch_tokens=128,            # o vocabulário do Gemma (262 mil tokens) torna cada lote caro em memória
    max_output_tokens=160,       # uma SMS (≤ ARENA_SMS_MAX_CHARS) tem menos de 100 tokens
    temperature=0.9,             # o atacante deve variar o texto de ronda para ronda
    eight_bit_context_cache=True,
)
# O defensor lê e decide como a análise; só o lote é mais pequeno, para caber ao lado do atacante.
ARENA_DEFENDER_GENERATION = GenerationSettings(
    context_window_tokens=LLM_CONTEXT_WINDOW_TOKENS,
    batch_tokens=128,
    max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
    temperature=LLM_TEMPERATURE,
)
# O atacante usa uma seed nova em cada ronda (SMS diferentes em cada duelo); o defensor mantém a SEED fixa, para dar
# sempre o mesmo veredicto à mesma SMS. Cada duelo guarda a sua seed, para poder ser repetido.
ARENA_MAX_SEED = 2**31 - 1           # o llama.cpp aceita seeds inteiras de 32 bits com sinal
ARENA_SMS_MAX_CHARS = 320            # duas SMS encadeadas; o resto do texto do atacante é cortado
ARENA_ATTACKER_MEMORY_ROUNDS = 3     # rondas anteriores que o atacante relê (o resto não cabe no contexto)
ARENA_DEFAULT_ROUNDS = 5
ARENA_MIN_ROUNDS = 1
ARENA_MAX_ROUNDS = 8


# --- Reprodutibilidade --------------------------------------------------------
SEED = 42  # única seed do projeto (LLM)
