# Corpus do ScamSherlock

O ScamSherlock analisa uma SMS com um **LLM local + RAG**. O corpus é a biblioteca que o RAG pesquisa:

| Ficheiro | O que é | Para quê |
|---|---|---|
| `documents.jsonl` (80) → `chunks.jsonl` (294) | alertas e guias oficiais, limpos e cortados em excertos | a «biblioteca» que o RAG pesquisa e o LLM cita |

As SMS de teste não fazem parte do corpus: estão em `data/ptpt_sms.csv`. O texto foi transcrito das capturas por um LLM (Claude); o rótulo de cada SMS (fraude, legítima…) foi dado à mão pelo autor.
Não há classificador treinado: as SMS não são dados de treino.

```bash
python3 -m scripts.corpus.build_corpus                          # constrói tudo (com os originais em disco, offline)
python3 -m rag.search "encomenda retida taxa alfandegária"      # pesquisar os chunks
```

## Construção (`scripts/corpus/build_corpus.py`)

```text
data/sources_manifest.json                      lista curada das fontes (versionada)
  1. scripts/corpus/fetch_corpus.py              Internet · → data/corpus/raw/ (39 HTML/PDF; só o que falta)
  2. rag/ingest.py                               → data/corpus/documents.jsonl
  3. rag/chunking.py                             → data/corpus/chunks.jsonl
  4. validação (IDs únicos, chunks = fatias exatas do documento)
```

`data/corpus/` não é versionado (licenças por confirmar). Os ficheiros em `raw/` nunca são alterados; `--refresh` guarda uma cópia em `data/corpus_backup_<data>/` antes de refazer.

## Fontes

| ID | Entidade | Tipo | Docs | Período | Chunks | Licença |
|---|---|---|---:|---|---:|---|
| CTT | [CTT](https://www.ctt.pt/transversais/alertas-de-phishing) | empresa imitada | 42 ¹ | 2024–26 | 39 | por verificar |
| MP | [Gabinete Cibercrime – PGR](https://cibercrime.ministeriopublico.pt/actividade) | Ministério Público | 15 | 2019–26 | 116 | por verificar |
| BCP | Millennium bcp | banco | 5 | 2022–24 | 18 | por verificar |
| AT | Autoridade Tributária | entidade pública | 4 | 2024–26 | 7 | por verificar |
| DECO | DECO PROteste | assoc. consumidores | 5 | 2024–26 | 47 | **restrita** ² |
| CGD | Caixa Geral de Depósitos | banco | 4 | 2026 ⁴ | 11 | por verificar |
| EREDES | [E-REDES](https://www.e-redes.pt/pt-pt/tentativas-de-fraude) | distribuidora de eletricidade | 1 | — ⁴ | 2 | por verificar |
| GOV | gov.pt / ARTE | entidade pública | 1 | 2026 | 9 | por verificar |
| SNS | Governo / SNS | entidade pública | 1 | 2025 | 2 | por verificar |
| BDP | Banco de Portugal | regulador (PDF) | 1 | 2022 ³ | 22 | por verificar |
| CNCS | CNCS | entidade pública (PDF) | 1 | 2023 ³ | 21 | por verificar |

¹ 41 alertas sobre SMS (de 61 entradas da página) + 1 de conselhos gerais. 4 são cópias exatas de outros (não geram chunks) e 33 estão em 12 grupos de reformulações do mesmo alerta. Nada é apagado.
² «reprodução só para fins não comerciais com consentimento expresso da DECO PROteste».
³ data do manifesto = data de criação do PDF; a brochura BDP indica 2018. As datas dos 15 alertas MP coincidem com a data impressa no documento.
⁴ as páginas «Fraude associada a ofertas de emprego» e «money mule» da CGD e a da E-REDES não têm data (`publication_date: null`).

## Formatos

**Documento:** `doc_id` (`FONTE-AAAA-MM-DD-hash`, estável) · `source_id` · `title` · `organization` · `publication_date` (nunca inventada; `null` se não existir) · `source_url` · `source_file` · `retrieved_at` (data do ficheiro descarregado) · `content_license` · `themes` · `text` (parágrafos separados por linha em branco, listas `- …`) · `blocks` (`[tipo, início, fim, página]` de cada título/parágrafo/item) · `image_urls` (capturas do alerta; usadas para encontrar as SMS de teste) · `duplicate_of` · `near_duplicate_group`.

**Chunk:** `chunk_id` (`<doc_id>-C001`) · `doc_id` · `text` = `documento.text[start_char:end_char]` · `start_char`/`end_char` · `page` (PDF) · `section` (último título) · `title` · `organization` · `publication_date` · `source_url` · `themes` · `near_duplicate_group` (para a pesquisa não devolver cinco alertas iguais).
~900 caracteres por chunk, máximo 1 400, sobreposição até 200 com frases inteiras (`config.CHUNK_*`).

**SMS:** `message_id` · `text` (normalizado: acentos, maiúsculas e pontuação mantidos) · `text_original` · `text_hash` · `sender` · `doc_id`/`alert_title`/`alert_date`/`image_url` (de onde veio) · `conversation_id`/`conversation_size` (mensagens da mesma captura) · `quality_flags` (`incomplete`, `url_only`) · `urls` (cada link e, se for o caso, a instituição de que é domínio oficial) · `suggestion` (o que o alerta CTT indica sobre a SMS; resposta esperada para a avaliação final, não dada ao LLM) · `exact_duplicate_of`.
`is_sms` só diz se a imagem era uma SMS ou um site; não é a classe.

## O que foi corrigido na versão anterior (auditoria de 13/11/2026)

A ingestão antiga gerava 71 documentos com estes problemas, agora resolvidos em `rag/ingest.py`:

- texto todo numa linha (sem parágrafos, listas nem títulos);
- seletores CSS a apanhar elementos aninhados, com texto em duplicado (10 ficheiros);
- cabeçalho da PGR a meio do texto dos 14 PDF do MP; rodapés e translineação no PDF do CNCS;
- 5 alertas CTT apagados por serem parecidos com outros, e com eles as SMS das suas capturas;
- 52 SMS escritas dentro do texto do RAG como «Exemplo de SMS fraudulenta», com um rótulo nunca confirmado. Estavam no índice pesquisável, o que tornaria a avaliação falsa (PRD §3);
- `--refresh` apagava os originais, que não estão no git.

## Limitações e lacunas

- **SMS de teste dos CTT:** as 24 de teste foram transcritas por um LLM (Claude) das capturas publicadas nos alertas e rotuladas à mão pelo autor (até 15/11/2026 eram lidas por um modelo de visão local, sem conferência; a comparação com as imagens encontrou 4 erros, um deles uma SMS reduzida ao link). São todas de entregas e só 4 são legítimas.
- **Corpus:** nenhum documento sobre burlas em plataformas de compra e venda, falso apoio técnico, falsos prémios/«saldo disponível» nem «número errado» (não se encontrou um alerta oficial português sobre estes dois). Só 1–2 sobre burla familiar, serviços públicos digitais, Segurança Social, energia e portagens.
- **Fontes acrescentadas a 11/12/2026** (burlas de emprego, que eram ~15 das SMS de teste e não tinham alerta pesquisável): alerta MP «trabalho online» (2023), CGD «ofertas de emprego» e «money mule», E-REDES. Foram escolhidas depois de ver que tipos de burla do conjunto de teste não tinham fonte, por isso os números da avaliação ficam otimistas; nenhuma SMS de teste está copiada no corpus (`tests/test_corpus_leakage.py`: nenhuma sequência de 8 palavras em comum). Para estes casos o sistema tem de dizer «inconclusivo».
- **Fontes a avaliar** (nada descarregado; confirmar URL e condições de reutilização antes): Polícia Judiciária, PSP/GNR, Portal do Cliente Bancário (Banco de Portugal), CNCS, Segurança Social, SNS 24, IEFP, centros de ajuda OLX/Vinted, Microsoft (burlas de suporte técnico). Para acrescentar: manifesto → `build_corpus`.
- **Segurança:** SMS e documentos são dados não fiáveis; nenhum link é seguido. A construção corre com a rede bloqueada (verificado por teste).
