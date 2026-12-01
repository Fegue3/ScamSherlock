# ScamSherlock

Sistema local de análise e explicação de possíveis fraudes por SMS em português,
com um LLM local e RAG sobre alertas oficiais. Documentação: [Corpus](docs/CORPUS.md). O plano com que o
projeto começou está em [docs/PRD/](docs/PRD/PRD.md).

## 1. Configuração inicial

```bash
python3 -m pip install --user --break-system-packages -r requirements.txt
python3 -m scripts.setup.download_models      # LLM candidatos (.gguf) -> models/llm/
python3 -m scripts.corpus.build_corpus         # opcional: refazer o corpus -> data/corpus/ (documentos e chunks)
```

Os chunks e os documentos já vêm em `data/corpus/`: a app e a avaliação correm sem este passo. O `build_corpus` descarrega as fontes (só o que ainda falta) e depois, offline, gera os documentos limpos e os
chunks do RAG, e valida tudo.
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

Corre o conjunto final de 118 SMS reais (as 24 de teste dos alertas CTT e as 94 recebidas pelo grupo, em
`data/ptpt_sms.csv`; cópias contam uma vez) **com RAG** e com o **LLM sozinho**, e mede veredicto (no total e por
origem), pesquisa (Recall@k, MRR, só nas SMS CTT, que têm alerta de origem) e citações. A seed vai em cada pedido ao LLM
e o modelo começa cada pedido sem o estado do anterior: o veredicto de uma SMS não depende das que foram analisadas antes. O `summary.json` guarda a impressão digital
(SHA-256) dos dados e do modelo, o commit do git e as versões usadas.

Arena (um LLM sem recusas escreve burlas, o ScamSherlock tenta apanhá-las):

```bash
python3 -m scripts.arena_tournament --name torneios                            # → results/arena/torneios/
SCAMSHERLOCK_LLM=qwen2.5-3b python3 -m scripts.evaluate --name arena/defensor_3b   # o defensor nas 118 SMS reais
```

O defensor da arena é o 3B, porque o 7B da análise não cabe na GPU de 6 GB ao lado do atacante.

Para provar o funcionamento offline, correr com o Wi-Fi desligado.

## 4. Estrutura

- `app.py`: interface Streamlit (só em localhost, sem telemetria: `.streamlit/config.toml`)
- `app_arena.py`: aba «Arena» da interface (atacante contra defensor)
- `core/`: análise de uma SMS (RAG + LLM, `analysis.py`), prompts, LLM local, duelos da arena (`arena.py`)
- `rag/`: ingestão (extração e limpeza), chunking, pesquisa (TF-IDF)
- `data/ptpt_sms.csv`: conjunto de teste, SMS reais transcritas à mão (capturas em `../Fotos-Scam/`, fora do git)
- `results/`: saídas da avaliação (entregues no ZIP)
- `scripts/`: `setup/` (modelos), `corpus/` (construir o corpus), `llm/` (comparar os LLM),
  `evaluate.py` (avaliação), `arena_tournament.py` (torneios da arena).
  Correm-se sempre da raiz como módulo: `python3 -m scripts.<pasta>.<script>`
- `data/sources_manifest.json` e `data/corpus/{chunks,documents}.jsonl`: versionados; `models/` e `data/corpus/raw/`:
  **não entregar** (excluídos pelo `.gitignore`)
