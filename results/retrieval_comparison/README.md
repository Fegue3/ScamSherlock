# Comparação dos métodos de pesquisa (o «R» do RAG)

As mesmas 118 SMS, com o mesmo prompt, o mesmo LLM (Qwen2.5-7B) e o mesmo corpus (294 chunks). Só muda a pesquisa. O híbrido é o sistema final: os seus resultados estão em [`../final/`](../final/).

| Pesquisa | Certas | Burlas apanhadas | Legítimas aceites | Falsos alarmes | Inconclusivas | MRR@4 (SMS CTT) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| TF-IDF ([`tfidf/`](tfidf/)) | 104 | 75/78 | 29/40 | 10 | 3 | 0,62 |
| Embeddings bge-m3 ([`embeddings/`](embeddings/)) | 103 | 76/78 | 27/40 | 10 | 4 | 0,59 |
| **Híbrida, RRF** ([`../final/`](../final/)) | **106** | **77/78** | **29/40** | **7** | 5 | **0,65** |

Comparação SMS a SMS (teste de McNemar exato): híbrida contra TF-IDF, 5 contra 3 (p = 0,73); híbrida contra
embeddings, 7 contra 4 (p = 0,55); TF-IDF contra embeddings, 6 contra 5 (p = 1,00). Com 118 SMS nenhuma diferença
entre os métodos é significativa. A diferença do RAG para o LLM sozinho é: 26 contra 4 com a pesquisa híbrida
(p = 0,0001).

Os modos só com TF-IDF e só com embeddings foram retirados do código depois desta comparação. Para os reproduzir:
`git checkout ceb1be7`, depois `SCAMSHERLOCK_RETRIEVAL=<tfidf|embeddings> python3 -m scripts.evaluate --name <pasta>`.
