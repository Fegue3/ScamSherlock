# ScamSherlock

Sistema local de análise e explicação de possíveis fraudes por SMS em português,
com um LLM local e RAG sobre alertas oficiais. Documentação em `docs/`: [PRD](docs/PRD.md) e [Corpus](docs/CORPUS.md).

## 1. Configuração inicial

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
python3 -m scripts.setup.download_models      # LLM candidatos (.gguf + projetor de visão) -> models/llm/
python3 -m scripts.corpus.build_corpus         # corpus -> data/corpus/ (documentos, chunks, SMS de teste)
```

O `build_corpus` descarrega as fontes e transcreve as capturas de SMS (só o que ainda falta) e depois,
offline, gera os documentos limpos, os chunks do RAG e as SMS de teste, e valida tudo.
Ver [docs/CORPUS.md](docs/CORPUS.md).

### LLM na GPU (NVIDIA)

Requer o CUDA toolkit (`sudo apt install nvidia-cuda-toolkit`). O CUDA 12.4 não aceita gcc > 13,
por isso compila-se com o `g++-13`. `86` é a arquitetura da RTX 3060; ajustar à GPU usada.

```bash
CUDAHOSTCXX=/usr/bin/g++-13 \
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13" \
python3 -m pip install --user --break-system-packages --force-reinstall --no-deps --no-cache-dir llama-cpp-python
```

Variável opcional: `SCAMSHERLOCK_LLM=qwen3.5-4b` escolhe o modelo (por defeito `qwen2.5-7b`, escolhido pela avaliação; ver `config.LLM_MODELS`).
Sem GPU NVIDIA, o `llama-cpp-python` compila só para CPU e corre lá automaticamente.

Comparar os modelos: `python3 -m scripts.llm.benchmark_llm`.

## 2. Usar, experimentar e testar

Correr sempre **dentro da pasta `ScamSherlock`**: só aí o Streamlit lê `.streamlit/config.toml`
(página só neste computador, sem telemetria).

```bash
streamlit run app.py                               # interface (abre em http://localhost:8501)
python3 -m rag.search "…"                          # pesquisar os chunks (TF-IDF)
python3 -m pytest -q
```

## 3. Avaliação (reproduzível)

```bash
python3 -m scripts.evaluate      # → results/final/ (~20 min na GPU, com o portátil ligado à corrente)
```

Corre o conjunto final de 117 SMS reais (as 24 de teste dos alertas CTT e as 93 recebidas pelo grupo, em
`data/ptpt_sms.csv`; cópias contam uma vez) **com RAG** e com o **LLM sozinho**, e mede veredicto (no total e por
origem), pesquisa (Recall@k, MRR, só nas SMS CTT, que têm alerta de origem) e citações. A seed vai em cada pedido ao LLM:
repetir com os mesmos dados e o mesmo modelo dá ficheiros iguais. O `summary.json` guarda a impressão digital
(SHA-256) dos dados e do modelo, o commit do git e as versões usadas.

Para provar o funcionamento offline, correr com o Wi-Fi desligado.

## 4. Estrutura

- `app.py`: interface Streamlit (só em localhost, sem telemetria: `.streamlit/config.toml`)
- `core/`: análise de uma SMS (RAG + LLM, `analysis.py`), prompts, LLM local
- `rag/`: ingestão (extração e limpeza), chunking, pesquisa (TF-IDF)
- `dataset/`: SMS reais de teste (a partir das transcrições das capturas CTT)
- `results/`: saídas da avaliação (entregues no ZIP)
- `scripts/`: `setup/` (modelos), `corpus/` (construir o corpus e as SMS de teste), `llm/` (comparar os LLM),
  `evaluate.py` (avaliação).
  Correm-se sempre da raiz como módulo: `python3 -m scripts.<pasta>.<script>`
- `data/sources_manifest.json`: versionado; `models/`, `data/corpus/`:
  **não entregar** (excluídos pelo `.gitignore`)
