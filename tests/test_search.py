"""Pesquisa TF-IDF sobre os chunks."""

from rag.search import TfidfRetriever, collapse_results, tokenize


def test_tokenizer_folds_accents_so_sms_match_alerts():
    assert tokenize("Taxas ALFANDEGÁRIAS da encomenda") == tokenize("taxas alfandegarias da encomenda")


def test_tfidf_ranks_the_relevant_text_first():
    texts = ["encomenda retida na alfândega com taxa", "banco pede código de autorização", "dívida às finanças"]
    retriever = TfidfRetriever().fit(texts)
    results = retriever.search("SMS sobre taxa alfandegaria de encomenda", top_k=3)
    assert results[0][0] == 0


def test_collapse_keeps_best_result_per_group():
    results = [(0, 0.9), (1, 0.8), (2, 0.7)]
    assert collapse_results(results, ["docA", "docA", "docB"], top_k=5) == [(0, 0.9), (2, 0.7)]

