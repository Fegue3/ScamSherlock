"""Avaliação: escolha das SMS de teste, alerta relevante, posição na pesquisa e métricas."""

import pytest

from scripts.evaluate import load_ptpt_messages, relevant_doc_ids, split_by_conversation, relevant_rank, retrieval_metrics, select_test_messages, verdict_metrics


def message(message_id, label, doc_id="A", duplicate_of=None, conversation_id=None):
    return {"message_id": message_id, "suggestion": {"label": label}, "exact_duplicate_of": duplicate_of, "doc_id": doc_id,
            "conversation_id": conversation_id or message_id}


def test_only_labelled_messages_and_one_copy_each():
    messages = [message("1", "fraudulent"), message("2", None), message("3", "fraudulent", duplicate_of="1")]
    assert [m["message_id"] for m in select_test_messages(messages)] == ["1"]


def test_relevant_alert_includes_the_original_and_its_rewordings():
    documents = {"A": {"doc_id": "A", "duplicate_of": "B", "near_duplicate_group": None},
                 "B": {"doc_id": "B", "duplicate_of": None, "near_duplicate_group": "G"},
                 "C": {"doc_id": "C", "duplicate_of": None, "near_duplicate_group": "G"},
                 "D": {"doc_id": "D", "duplicate_of": None, "near_duplicate_group": None}}
    assert relevant_doc_ids(message("1", "fraudulent", doc_id="A"), documents) == {"B", "C"}


def test_rank_of_the_relevant_alert_and_retrieval_metrics():
    excerpts = [{"doc_id": "X"}, {"doc_id": "C"}]
    assert relevant_rank(excerpts, {"C"}) == 2
    assert relevant_rank(excerpts, {"Z"}) is None
    metrics = retrieval_metrics([1, 2, None, None])
    assert metrics["recall@1"] == 0.25
    assert metrics["mrr@4"] == pytest.approx((1 + 0.5) / 4)


def test_verdict_metrics_read_inconclusive_two_ways():
    expected = ["fraudulent", "fraudulent", "fraudulent", "legitimate", "legitimate"]
    predicted = ["fraudulent", "inconclusive", "legitimate", "fraudulent", "legitimate"]
    metrics = verdict_metrics(expected, predicted)
    assert metrics["inconclusive"] == 1
    assert metrics["decided_cases"]["fraud"]["recall"] == 0.5          # 1 de 2 fraudes decididas
    assert metrics["all_cases"]["fraud_caught"] == pytest.approx(1 / 3)  # o inconclusivo não apanhou a fraude
    assert metrics["all_cases"]["false_alarms"] == 1
    assert metrics["confusion_matrix"] == [[1, 1, 1], [1, 1, 0]]


def test_split_keeps_conversations_together_and_shares_the_legitimate_ones():
    messages = [message("1", "fraudulent", conversation_id="c1"), message("2", "legitimate", conversation_id="c1"),
                message("3", "fraudulent", conversation_id="c2"), message("4", "legitimate", conversation_id="c2"),
                message("5", "fraudulent", conversation_id="c3"), message("6", "fraudulent", conversation_id="c4")]
    subsets = split_by_conversation(messages)
    for subset in subsets.values():
        assert len({m["conversation_id"] for m in subset}) * 2 >= 2
        assert sum(m["suggestion"]["label"] == "legitimate" for m in subset) == 1
    assert split_by_conversation(messages) == subsets          # determinística



def test_ptpt_keeps_labelled_messages_and_one_copy_each(tmp_path):
    path = tmp_path / "ptpt.csv"
    path.write_text("message_id,capture,sender,received,label,text,note,duplicate_of\n"
                    "a,1.jpeg,X,,fraudulent,Pague em ctt-taxas.com,,\n"
                    "b,2.jpeg,X,,,Publicidade,sem rótulo,\n"
                    "c,3.jpeg,X,,legitimate,\"Olá\nAté logo\",,\n"
                    "d,4.jpeg,X,,fraudulent,Pague em ctt-taxa.com,só muda o link,a\n", encoding="utf-8")
    messages = load_ptpt_messages(path)
    assert [m["message_id"] for m in messages] == ["a", "c"]
    assert messages[1]["text"] == "Olá\nAté logo"


def test_summary_measures_retrieval_only_on_sms_with_a_source_alert_and_splits_by_origin():
    from scripts.evaluate import summarize
    def row(origin, expected, verdict, rank):
        return {"origin": origin, "expected": expected, "rag_verdict": verdict, "baseline_verdict": verdict,
                "alert_rank": rank, "rag_citations": 0, "rag_cites_source_alert": False, "rag_warnings": 0,
                "message_id": origin, "text": "", "rag_explanation": ""}
    rows = [row("ctt", "fraudulent", "fraudulent", 1), row("ptpt", "legitimate", "legitimate", None)]
    summary = summarize(rows, [True, False])
    assert summary["retrieval"]["recall@1"] == 1.0          # a SMS pt-PT sem alerta não conta como falha da pesquisa
    assert set(summary["by_origin"]) == {"ctt", "ptpt"}
