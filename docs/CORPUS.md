# Corpus do ScamSherlock

O ScamSherlock analisa uma SMS com um **LLM local + RAG**. O corpus tem duas partes:

| Ficheiro | O que é | Para quê |
|---|---|---|
| `documents.jsonl` (76) → `chunks.jsonl` (277) | alertas e guias oficiais, limpos e cortados em excertos | a «biblioteca» que o RAG pesquisa e o LLM cita |
| `sms.jsonl` (57) | SMS reais das capturas publicadas nos alertas CTT | testar o sistema; no fim, medir se o veredicto do LLM acerta |

Não há classificador treinado: as SMS não são dados de treino. A avaliação (`scripts/evaluate.py`) usa-as; ver o README.

```bash
python3 -m scripts.corpus.build_corpus                          # constrói tudo (com os originais em disco, offline)
python3 -m rag.search "encomenda retida taxa alfandegária"      # pesquisar os chunks
```

## Construção (`scripts/corpus/build_corpus.py`)

```text
data/sources_manifest.json                      lista curada das fontes (versionada)
  1. scripts/corpus/fetch_corpus.py              Internet · → data/corpus/raw/ (35 HTML/PDF; só o que falta)
  2. scripts/corpus/transcribe_ctt_sms.py        visão local · → ctt_sms_transcriptions.json (só o que falta)
  3. rag/ingest.py                               → data/corpus/documents.jsonl
  4. rag/chunking.py                             → data/corpus/chunks.jsonl
  5. dataset/sms.py                              → data/corpus/sms.jsonl
  6. validação (IDs únicos, chunks = fatias exatas do documento, SMS sem classe)
```

`data/corpus/` não é versionado (licenças por confirmar). Os ficheiros em `raw/` nunca são alterados; `--refresh` guarda uma cópia em `data/corpus_backup_<data>/` antes de refazer.

## Fontes

| ID | Entidade | Tipo | Docs | Período | Chunks | Licença |
|---|---|---|---:|---|---:|---|
| CTT | [CTT](https://www.ctt.pt/transversais/alertas-de-phishing) | empresa imitada | 42 ¹ | 2024–26 | 39 | por verificar |
| MP | [Gabinete Cibercrime – PGR](https://cibercrime.ministeriopublico.pt/actividade) | Ministério Público | 14 | 2019–26 | 106 | por verificar |
| BCP | Millennium bcp | banco | 5 | 2022–24 | 18 | por verificar |
| AT | Autoridade Tributária | entidade pública | 4 | 2024–26 | 7 | por verificar |
| DECO | DECO PROteste | assoc. consumidores | 5 | 2024–26 | 47 | **restrita** ² |
| CGD | Caixa Geral de Depósitos | banco | 2 | 2026 | 6 | por verificar |
| GOV | gov.pt / ARTE | entidade pública | 1 | 2026 | 9 | por verificar |
| SNS | Governo / SNS | entidade pública | 1 | 2025 | 2 | por verificar |
| BDP | Banco de Portugal | regulador (PDF) | 1 | 2022 ³ | 22 | por verificar |
| CNCS | CNCS | entidade pública (PDF) | 1 | 2023 ³ | 21 | por verificar |

¹ 41 alertas sobre SMS (de 61 entradas da página) + 1 de conselhos gerais. 4 são cópias exatas de outros (não geram chunks) e 33 estão em 12 grupos de reformulações do mesmo alerta. Nada é apagado.
² «reprodução só para fins não comerciais com consentimento expresso da DECO PROteste».
³ data do manifesto = data de criação do PDF; a brochura BDP indica 2018. As datas dos 14 alertas MP coincidem com a data impressa no documento.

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

- **SMS de teste:** todas de entregas (CTT/«Correio»/DHL) e só 9 candidatas a legítimas. O texto vem de um modelo de visão e não foi conferido letra a letra. 2 capturas ocultam parte do texto e 15 SMS usam formas do português do Brasil.
- **Corpus:** nenhum documento sobre burlas em plataformas de compra e venda nem sobre falso apoio técnico. Só 1–2 sobre burla familiar, emprego (ambos DECO, licença restrita), serviços públicos digitais, Segurança Social, energia e portagens. Para estes casos o sistema tem de dizer «inconclusivo».
- **Fontes a avaliar** (nada descarregado; confirmar URL e condições de reutilização antes): Polícia Judiciária, PSP/GNR, Portal do Cliente Bancário (Banco de Portugal), CNCS, Segurança Social, SNS 24, IEFP, centros de ajuda OLX/Vinted, Microsoft (burlas de suporte técnico). Para acrescentar: manifesto → `build_corpus`.
- **Segurança:** SMS e documentos são dados não fiáveis; nenhum link é seguido. A construção corre com a rede bloqueada (verificado por teste).
