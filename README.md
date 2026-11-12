# ScamSherlock

Sistema local de deteção e explicação de possíveis fraudes por SMS em português,
com classificação TF-IDF, RAG e um LLM local. Documentação em `docs/`: [PRD](docs/PRD.md) e [Corpus](docs/CORPUS.md).

## 1. Configuração inicial

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
python3 scripts/download_models.py      # LLM candidatos (.gguf + projetor de visão) -> models/llm/
python3 scripts/build_corpus.py         # corpus RAG -> data/corpus/documents.jsonl
```

O `build_corpus.py` corre três passos, que também se podem correr à parte:
`scripts/fetch_corpus.py` (descarrega as fontes de `data/sources_manifest.json`),
`scripts/transcribe_ctt_sms.py` (lê o texto das capturas de SMS com o LLM local com visão) e
`python3 -m rag.ingest` (offline: gera os documentos). Ver [docs/CORPUS.md](docs/CORPUS.md).

### LLM na GPU (NVIDIA)

Requer o CUDA toolkit (`sudo apt install nvidia-cuda-toolkit`). O CUDA 12.4 não aceita gcc > 13,
por isso compila-se com o `g++-13`. `86` é a arquitetura da RTX 3060; ajustar à GPU usada.

```bash
CUDAHOSTCXX=/usr/bin/g++-13 \
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13" \
python3 -m pip install --user --break-system-packages --force-reinstall --no-deps --no-cache-dir llama-cpp-python
```

Variável opcional: `SCAMSHERLOCK_LLM=qwen2.5-7b` escolhe o modelo (por defeito `qwen3.5-4b`; ver `config.LLM_MODELS`).
Sem GPU NVIDIA, o `llama-cpp-python` compila só para CPU e corre lá automaticamente.

Comparar os modelos: `python3 scripts/benchmark_llm.py`.

## 2. Experimentar e testar

```bash
python3 scripts/try_sms.py     # experimentar o LLM com SMS escritas à mão
python3 -m pytest -q
```

Para provar o funcionamento offline, correr com o Wi-Fi desligado.

## 3. Estrutura

- `core/`: pré-processamento, indícios, classificador, política de risco, LLM, pipeline
- `rag/`: ingestão, chunking, pesquisa lexical/semântica/híbrida
- `scripts/`: preparação de dados, treino, índices, experimentação
- `evaluation/`: métricas e experiências E1–E4
- `models/`, `data/raw|processed|corpus/`: **não entregar** (excluídos pelo `.gitignore`)
