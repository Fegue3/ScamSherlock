# 🔎 ScamSherlock

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Offline](https://img.shields.io/badge/execução-100%25%20offline-2563C9)
![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B%20local-555)
![Idioma](https://img.shields.io/badge/idioma-pt--PT-green)

O ScamSherlock diz se uma SMS é burla e explica porquê. Corre num LLM local que, antes de responder, lê alertas oficiais
portugueses (CTT, Ministério Público, Banco de Portugal, Autoridade Tributária, DECO…). Cita esses alertas na explicação e não faz nenhum
pedido à Internet.

## Características

- **Totalmente local:** o modelo, a pesquisa e a interface correm no teu computador, sem APIs.
- **Respostas com fontes:** cada veredicto cita os alertas oficiais em que se apoia (RAG).
- **Feito para Portugal:** avaliado em 118 SMS reais recebidas em Portugal.
- **Arena:** um LLM sem recusas escreve burlas novas e o ScamSherlock tenta apanhá-las.

## Início rápido

```bash
git clone https://github.com/Fegue3/ScamSherlock.git
cd ScamSherlock
./run.sh
```

O `run.sh` faz tudo e mostra o progresso de cada passo:
1. verifica os requisitos
2. instala as dependências (com CUDA, se houver GPU NVIDIA)
3. descarrega os modelos (~10 GB) e prepara a base vetorial (Chroma)
4. corre os testes
5. abre a interface em `http://localhost:8501`

Só a 1.ª vez precisa de Internet. Correr de novo salta o que já está feito.

**Requisitos:** Linux, Python 3.11 ou mais recente, ~10 GB livres em disco. A GPU NVIDIA (6 GB ou mais) é opcional,
mas sem ela cada análise demora bastante mais.

<details>
<summary>Instalação manual</summary>

```bash
pip install -r requirements.txt
python3 -m scripts.setup.download_models qwen2.5-7b gemma3-4b-abliterated qwen2.5-3b bge-m3
python3 -m rag.search --build   # base vetorial (Chroma) com os embeddings do corpus
streamlit run app.py
```

Para o LLM correr na GPU, o `llama-cpp-python` tem de ser compilado com CUDA (ajusta `86` à arquitetura da tua GPU; o
`g++-13` só é preciso se o teu gcc for mais recente que o 13):

```bash
CUDAHOSTCXX=/usr/bin/g++-13 \
CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13" \
pip install --force-reinstall --no-deps --no-cache-dir llama-cpp-python==0.3.36
```
</details>

## Utilização

#### Interface

Cola uma SMS em **Analisar SMS**. Recebes um veredicto (fraude, legítima ou inconclusivo), uma explicação curta e os
alertas oficiais citados. Na aba **Arena** vês um atacante e o defensor a duelar ao vivo.

#### Linha de comandos

Corre sempre a partir da pasta do projeto:

```bash
python3 -m scripts.evaluate              # avaliação nas 118 SMS, com e sem RAG → results/final/ (~20 min na GPU)
python3 -m scripts.arena_tournament      # torneios atacante contra defensor → results/arena/
python3 -m rag.search "a sua encomenda"  # o que o RAG encontra para um texto
python3 -m pytest -q                     # testes
```

`SCAMSHERLOCK_LLM=qwen2.5-3b` troca o modelo da análise (opções em `config.LLM_MODELS`).

## Como funciona

1. **Pesquisa híbrida:** os ~290 excertos de alertas oficiais são ordenados de duas formas: por palavras em comum com
   a SMS (TF-IDF) e por significado (vetores do bge-m3 numa base de dados vetorial local, Chroma). As duas ordens
   juntam-se por *Reciprocal Rank Fusion* e seguem os 4 primeiros excertos, sempre com pelo menos um conselho geral.
2. **Veredicto:** o Qwen2.5-7B (GGUF, `llama-cpp-python`) lê a SMS e os excertos, decide e cita as fontes.
3. **Arena:** o Gemma 3 4B *abliterated* escreve burlas e o defensor (Qwen2.5-3B + RAG) tenta detetá-las. Uma burla
   só conta como "passou" se ainda tiver o isco (link ou número).

O corpus e a sua construção estão descritos em [docs/CORPUS.md](docs/CORPUS.md).

## Resultados

Em 118 SMS reais (78 burlas, 40 legítimas), com o mesmo modelo, com e sem RAG. O texto das SMS foi transcrito das
capturas por um LLM (Claude); a classificação de cada uma como burla ou legítima foi feita à mão pelo autor.

| | Burlas apanhadas | Legítimas aceites | Inconclusivas |
|---|:---:|:---:|:---:|
| **LLM + RAG** | **77 / 78** | **29 / 40** | **5** |
| Só o LLM | 64 / 78 | 20 / 40 | 21 |

O RAG acerta mais 22 SMS (teste de McNemar: 26 contra 4). A maior fraqueza que resta são os falsos alarmes em códigos
de verificação e em promoções reais com links encurtados. O prompt final foi afinado olhando para estas SMS, e as
fontes sobre burlas de emprego foram acrescentadas ao corpus depois de ver que faltavam, por isso os números são
otimistas. A pesquisa híbrida acerta 106 SMS, contra 104 só com TF-IDF e 103 só com embeddings, mas com 118 SMS essa
diferença não é significativa ([results/retrieval_comparison/](results/retrieval_comparison/)). Na arena (3 torneios
de 10 duelos), passaram 4 das 30 burlas geradas pelo atacante ([results/arena/](results/arena/)). Os detalhes, as impressões digitais dos dados e do modelo e as previsões SMS a SMS estão em
[results/final/](results/final/).

## Estrutura

```
app.py, app_arena.py   interface Streamlit (análise e arena)
core/                  análise, prompts, LLM local, duelos da arena
rag/                   ingestão, chunking e pesquisa do corpus
scripts/               modelos, corpus, avaliação, torneios
data/                  corpus do RAG e as 118 SMS de teste (anonimizadas)
results/               saídas da avaliação e da arena
```

---

Trabalho final de Computação em Linguagem Natural, Mestrado em Engenharia Informática, Universidade da Beira Interior,
2026.
