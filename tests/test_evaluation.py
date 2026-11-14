"""Métricas (veredicto do LLM e pesquisa) e pesquisa TF-IDF."""

import pytest

from evaluation.metrics import (
    classification_errors,
    classification_report,
    evaluate_retrieval,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag.search import TfidfRetriever, collapse_results, tokenize

# --- Veredicto do LLM vs. resposta esperada -------------------------------------------------------------------------------------

def test_classification_report_matches_hand_computation():
    true = ["fraudulent", "fraudulent", "fraudulent", "legitimate", "legitimate"]
    predicted = ["fraudulent", "fraudulent", "legitimate", "fraudulent", "legitimate"]
    report = classification_report(true, predicted)

    assert report.accuracy == pytest.approx(3 / 5)
    assert report.precision == pytest.approx(2 / 3)
    assert report.recall == pytest.approx(2 / 3)
    assert report.f1 == pytest.approx(2 / 3)
    assert report.confusion_matrix["legitimate"]["fraudulent"] == 1
    assert report.macro_f1 == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_classification_refuses_unverified_labels():
    with pytest.raises(ValueError):
        classification_report(["unverified"], ["fraudulent"])


def test_false_positives_and_negatives_are_listed():
    records = [{"message_id": "a", "text": "x", "label": "legitimate"}, {"message_id": "b", "text": "y", "label": "fraudulent"}]
    errors = classification_errors(records, ["fraudulent", "legitimate"])
    assert [item["message_id"] for item in errors["false_positives"]] == ["a"]
    assert [item["message_id"] for item in errors["false_negatives"]] == ["b"]


# --- Recuperação ---------------------------------------------------------------------------------------

def test_retrieval_metrics():
    retrieved = ["d3", "d1", "d9"]
    relevant = {"d1", "d2"}
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k(retrieved, relevant, 2) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
    report = evaluate_retrieval({"q1": retrieved, "q2": ["x"]}, {"q1": relevant}, (1, 3))
    assert report["queries_evaluated"] == 1
    assert report["queries_without_relevance"] == ["q2"]
    assert report["mrr@3"] == 0.5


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

