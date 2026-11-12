# Corpus documental (RAG)

Fontes oficiais portuguesas sobre fraude por SMS, guardadas localmente e usadas como **evidência citável** pelo LLM.
Não é o dataset de treino do classificador (esse é o MOZ-Smishing; ver [PRD §8.1](PRD.md)).

**Estado:** 🟢 concluído · **71 documentos** · ~27,5 mil palavras · 10 fontes · 13 temas · 2019–2026 · recolha a 12/11/2026

```bash
python3 -m scripts.corpus.build_corpus                # recria tudo (descarregar → transcrever SMS → gerar documentos)
```

## Fontes

| ID | Entidade | Tipo | Docs | Período | Palavras/doc | Conteúdo | Relevância |
|---|---|---|---:|---|---:|---|:---:|
| CTT | [CTT](https://www.ctt.pt/transversais/alertas-de-phishing) | empresa imitada | 37 ¹ | 2024–26 | ~86 | alertas de entregas **+ texto real das SMS** (45 capturas transcritas) | ★★★ |
| MP | [Gabinete Cibercrime – PGR](https://cibercrime.ministeriopublico.pt/actividade) | Ministério Público | 14 | 2019–26 | ~780 | alertas detalhados: método, mensagem, recomendações | ★★★ |
| BCP | [Millennium bcp](https://ind.millenniumbcp.pt/pt/Documents/seguranca-primeiro/alertas/alerta-fraude-sms-novo-acesso-mbway-marco-2024.html) | banco | 5 | 2022–24 | ~310 | MB Way, códigos de autorização, falso colaborador | ★★★ |
| AT | [Autoridade Tributária](https://info.portaldasfinancas.gov.pt/pt/destaques/Paginas/Alerta-seguranca-02-11-2026.aspx) | entidade pública | 4 ² | 2024–26 | ~140 | dívidas fiscais, número falso | ★★★ |
| DECO | [DECO PROteste](https://www.deco.proteste.pt/tecnologia/ciberseguranca/noticias/ola-mae-ola-pai-defender-burlas) | assoc. consumidores | 5 | 2024–26 | ~980 | prémios, «Olá mãe/pai», MB Way, spoofing, SNS 24 | ★★★ |
| CGD | [Caixa Geral de Depósitos](https://www.cgd.pt/Ajuda/Seguranca/Pages/22-10-2026-fraude-sms-chamadas-falsas.aspx) | banco | 2 | 2026 | ~300 | SMS com número falso, spoofing do remetente | ★★☆ |
| GOV | [gov.pt / ARTE](https://www.gov.pt/informacoes-e-ajuda/burlas-e-sms-fraudulentas-em-nome-de-chave-movel-digital-gov-pt-ou-autenticacao-gov) | entidade pública | 1 | 2026 | ~900 | Chave Móvel Digital (com texto da SMS) | ★★☆ |
| SNS | [Governo / SNS](https://portugal.gov.pt/pt/gc25/comunicacao/noticias/governo-alerta-para-comunicacoes-fraudulentas-em-nome-do-sns) | entidade pública | 1 | 2025 | ~240 | falsas dívidas de urgência | ★★☆ |
| BDP | [Banco de Portugal](https://clientebancario.bportugal.pt/sites/default/files/2022-03/Brochura%23ficaadica.pdf) | regulador (PDF) | 1 | 2022 | ~2470 | boas práticas bancárias | ★☆☆ |
| CNCS | [CNCS](https://www.cncs.gov.pt/docs/lerantesclicardepois-1.pdf) | entidade pública (PDF) | 1 | 2023 | ~2210 | boas práticas gerais | ★☆☆ |
| ~~PJ~~ | [Polícia Judiciária](https://www.policiajudiciaria.pt/alertas-2/) | — | ❌ | — | — | certificado TLS incompleto; opcional, guardar pelo browser | — |

¹ 58 alertas → 34 sobre SMS → 36 após remover reformulações + 1 de conselhos gerais.
² 13 páginas analisadas → 4 alertas distintos (as restantes repetiam o mesmo texto).

## Cobertura temática

| Tema | Docs | | Tema | Docs | |
|---|---:|:---:|---|---:|:---:|
| Entregas | 37 | 🟢 | Entidades públicas / CMD | 2 | 🟡 |
| Bancos / MB Way | 14 | 🟢 | Segurança Social, Portagens, Energia | 1 cada | 🟡 |
| Finanças (AT) | 6 | 🟢 | Prémios, Reembolsos (TAP) | 1 cada | 🟡 |
| Boas práticas | 5 | 🟢 | «Olá mãe/pai», Emprego falso | 1 cada | 🟡 |
| Saúde (SNS) | 3 | 🟢 | | | |

> Os temas 🟡 têm poucos documentos, mas longos (MP/DECO, ~800–1000 palavras), por isso dão vários chunks.

## Texto das SMS nas imagens (CTT)

Os alertas CTT mostram a SMS falsa **só em imagem**. As 68 imagens foram lidas pelo **Qwen3.5-4B multimodal local** (`scripts/corpus/transcribe_ctt_sms.py`):

| Resultado | N.º |
|---|---:|
| Imagens analisadas | 68 |
| Capturas de SMS (as restantes são de sites falsos) | 45 |
| Mensagens rotuladas **fraudulentas** (links desarmados: `hxxps://ctt-envios[.]info`) | 43 |
| Mensagens **legítimas** dos CTT na mesma conversa (links `ctt.pt`) | 9 |

- **Validação:** amostra comparada visualmente com as imagens originais. Imagens pequenas são ampliadas para ≥600 px (abaixo disso o modelo trocava letras).
- **Descoberta útil:** em várias capturas as SMS legítimas e a falsa vêm do **mesmo remetente** («CTTEXPRESSO»): é *spoofing*. Por isso cada mensagem é rotulada à parte: só é «legítima» se todos os links forem para `ctt.pt`.
- **Limitação:** no alerta CTT de 11/02/2026 a captura publicada só mostra a mensagem legítima. O texto do alerta descreve a falsa, mas o exemplo dela não existe.

## Decisões de curadoria

| Decisão | Porquê |
|---|---|
| Só fontes **oficiais**, entidade imitada ou associação de consumidores; **sem notícias** | Evidência primária e citável |
| Só alertas sobre **mensagens escritas** (SMS e, no MP, WhatsApp com remetente falso «Seg-Social»/«SNS24») | Âmbito do MVP; o padrão é o mesmo |
| Reformulações removidas por **Jaccard ≥ 0,7**, só nos CTT | A página repete o mesmo modelo de alerta; fica a versão mais recente |
| Restantes fontes escolhidas **à mão** no manifesto | Ex.: páginas BCP partilham texto fixo que enganaria a deteção automática |
| Cabeçalhos/rodapés cortados por marcadores; frases repetidas e ícones removidos | Texto limpo para chunking e citação |
| Links das SMS fraudulentas **desarmados** | São conteúdo malicioso; o domínio continua legível como pista |
| Excluídos: alertas MP só de chamadas (PayPal, criptomoedas); CGD «geral» (igual a 17/06/2026) | Fora do âmbito ou duplicados |

## Esquema de cada documento

`doc_id` · `source_id` · `title` · `organization` · `publication_date` · `source_url` · `retrieved_at` · `content_license` · `themes` · `text`
IDs `<FONTE>-<AAAA>-<NNN>` por ordem cronológica (`0000` = sem data), p. ex. `MP-2026-002`. Ver [PRD §13.2](PRD.md).

## Pipeline

```text
data/sources_manifest.json              lista curada (entregue no ZIP)
   │ 1. scripts/corpus/fetch_corpus.py          Internet · 35 HTML/PDF → data/corpus/raw/
   │ 2. scripts/corpus/transcribe_ctt_sms.py    Internet + visão · → data/corpus/ctt_sms_transcriptions.json
   │ 3. python3 -m rag.ingest            offline · → data/corpus/documents.jsonl (71 docs)
   ▼
rag/chunking.py → índices lexical/semântico          (próximo passo)
```

Cada passo salta o que já está feito: repetir `scripts/corpus/build_corpus.py` não volta a descarregar nem a transcrever.

## Regras

- Recolha **só na preparação**; em execução o sistema usa apenas a cópia local.
- `data/corpus/` **não é entregue** no ZIP. Entrega-se o manifesto e este documento, que permitem recriar o corpus.
- Licenças: **por verificar** em geral. A DECO só permite reprodução não comercial com consentimento expresso: uso local para investigação, sem redistribuição.
- A leitura de imagens é **preparação do corpus**, não análise de imagens do utilizador (OCR de entrada continua fora do MVP, [PRD §5.4](PRD.md)).
- Nunca indexar SMS do conjunto de teste (anti-leakage, [PRD §8.5](PRD.md)).
