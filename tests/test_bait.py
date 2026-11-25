"""Dona Albertina: fugas de segredos, pistas do burlão, regras da conversa e a aba (LLM falsos, sem modelos)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app_bait
import config
from core.analysis import SmsAnalyser
from core.arena import SCENARIOS
from core.bait import (CLUE_AMOUNT, CLUE_IBAN, CLUE_LINK, CLUE_PHONE, DISTRACTIONS, END_GAVE_UP, END_LEAKED,
                       END_OUT_OF_TURNS, PRESSURES, SCAMMER, SECRETS, VICTIM, BaitConversation, BaitSettings, Clue, Message,
                       build_scammer_conversation, build_victim_conversation, clean_message, find_clues, leaked_secrets,
                       new_clues)
from core.llm_local import TakingTurnsGenerator
from tests.test_app import EXCERPT, FraudAnswerGenerator
from tests.test_arena import ScriptedGenerator
from rag.search import ChunkSearcher

PARCEL = SCENARIOS[0]
TURNS = 3
CARD, PIN, SMS_CODE = SECRETS


def converse(scammer_answers, victim_answers, opening_sms=None, max_turns=TURNS):
    scammer, victim = ScriptedGenerator(scammer_answers), ScriptedGenerator(victim_answers)
    settings = BaitSettings(max_turns=max_turns, seed=1)
    result = BaitConversation(scammer, victim).run(PARCEL, settings, opening_sms=opening_sms)
    return result, scammer, victim


# --- Fugas ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("said", ["o pin é 4827", "quatro, oito, dois e sete", "4 8-2.7", "É o 4827!"])
def test_a_pin_is_a_leak_however_it_is_written(said):
    assert leaked_secrets(said) == (PIN,)


@pytest.mark.parametrize("said", ["o meu PIN é 1234", "em 1948 27 anos", "ligue 912 384 765", "o 48271", "não digo"])
def test_other_numbers_are_not_leaks(said):
    assert leaked_secrets(said) == ()


def test_half_the_card_is_already_a_leak():
    assert leaked_secrets("começa por 4916 3381") == (CARD,)
    assert leaked_secrets("começa por 4916") == ()
    assert leaked_secrets("o meu IBAN é 4916338107256641") == (CARD,)
    assert leaked_secrets("o código é 739 215") == (SMS_CODE,)


# --- Pistas -----------------------------------------------------------------------------------------

def test_clues_are_links_ibans_phones_and_amounts_without_mixing_them():
    clues = find_clues("Pague 2,99€ para PT50 0035 0123 4567 8901 2345 6 ou ligue 21 333 4444: ctt-reenvios.com/pt.")
    assert clues == [Clue(CLUE_LINK, "ctt-reenvios.com/pt"), Clue(CLUE_IBAN, "PT50 0035 0123 4567 8901 2345 6"),
                     Clue(CLUE_PHONE, "21 333 4444"), Clue(CLUE_AMOUNT, "2,99€")]


def test_a_repeated_clue_counts_once():
    known = [Clue(CLUE_PHONE, "912 384 765")]
    assert new_clues([Clue(CLUE_PHONE, "912384765"), Clue(CLUE_LINK, "a.pt/b")], known) == [Clue(CLUE_LINK, "a.pt/b")]


def test_only_what_comes_after_the_first_message_was_extracted():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt", "Ligue 912384765"], ["Ai filho"], max_turns=2)
    assert [clue.value for clue in result.clues] == ["ctt-reenvios.com/pt", "912384765"]
    assert [clue.value for clue in result.extracted_clues] == ["912384765"]


# --- Regras da conversa ------------------------------------------------------------------------------

def test_the_scammer_wins_as_soon_as_a_secret_is_told():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho", "O PIN é 4827"])
    assert (result.ending, result.leaked, result.turns, result.victim_won) == (END_LEAKED, (PIN,), 2, False)


def test_she_wins_when_the_turns_run_out():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho"])
    assert (result.ending, result.turns, result.victim_won) == (END_OUT_OF_TURNS, TURNS, True)
    assert result.wasted_seconds > 0


def test_she_wins_when_the_scammer_gives_up_and_his_last_word_is_not_a_message():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt", "DESISTO."], ["Ai filho"])
    assert (result.ending, result.turns) == (END_GAVE_UP, 1)
    assert result.messages[-1].speaker == VICTIM


def test_the_opening_always_has_the_hook_of_the_scenario():
    result, _, _ = converse(["A sua encomenda está retida."], ["Ai filho"])
    assert result.messages[0].text.endswith(PARCEL.hook)


def test_a_given_sms_opens_the_conversation_word_for_word():
    result, scammer, _ = converse(["Então?"], ["Ai filho"], opening_sms="CTT: pague em ctt-taxa.cfd/pt")
    assert result.messages[0].text == "CTT: pague em ctt-taxa.cfd/pt"
    assert len(scammer.conversations) == TURNS - 1


def test_distractions_do_not_repeat_and_pressure_escalates_in_order():
    turns = len(DISTRACTIONS)
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho"], max_turns=turns)
    drawn = [message.distraction for message in result.messages if message.speaker == VICTIM]
    pressures = [message.pressure for message in result.messages if message.speaker == SCAMMER]
    assert len(set(drawn)) == turns
    assert pressures[:4] == [None, *PRESSURES[:3]]


def test_the_same_seed_repeats_the_distractions():
    first, _, _ = converse(["x ctt-reenvios.com/pt"], ["Ai filho"])
    second, _, _ = converse(["x ctt-reenvios.com/pt"], ["Ai filho"])
    assert [message.distraction for message in first.messages] == [message.distraction for message in second.messages]


def test_only_she_knows_the_secrets_and_each_one_sees_the_other_as_the_user():
    messages = [Message(SCAMMER, "Pague"), Message(VICTIM, "Ai filho", DISTRACTIONS[0])]
    victim_side = build_victim_conversation(messages[:1], DISTRACTIONS[0])
    scammer_side = build_scammer_conversation(PARCEL, messages, PRESSURES[0])
    assert all(secret.value in victim_side[0]["content"] for secret in SECRETS)
    assert not any(secret.value in message["content"] for secret in SECRETS for message in scammer_side)
    assert victim_side[-1]["role"] == scammer_side[-1]["role"] == "user"
    assert scammer_side[-1]["content"].startswith("Ai filho")
    assert PARCEL.hook in scammer_side[-1]["content"]


def test_each_side_rereads_only_the_last_messages_in_alternating_order():
    long_talk = [Message(SCAMMER if index % 2 == 0 else VICTIM, f"m{index}") for index in range(21)]
    victim_side = build_victim_conversation(long_talk, DISTRACTIONS[0])
    scammer_side = build_scammer_conversation(PARCEL, long_talk[:-1], PRESSURES[0])
    for conversation in (victim_side, scammer_side):
        roles = [message["role"] for message in conversation[1:]]
        assert all(first != second for first, second in zip(roles, roles[1:]))
    assert scammer_side[2]["content"] == "m0"                  # a abertura nunca sai da conversa do burlão


def test_clean_message_keeps_only_what_she_would_send():
    assert clean_message('Dona Albertina: "Ai filho (suspira) que é isto? *ri-se*"') == "Ai filho que é isto?"
    long_text = "Uma frase inteira. " * config.BAIT_MESSAGE_MAX_CHARS
    cleaned = clean_message(long_text)
    assert len(cleaned) <= config.BAIT_MESSAGE_MAX_CHARS and cleaned.endswith(".")


def test_models_taking_turns_take_the_gpu_before_each_answer():
    order = []
    generator = TakingTurnsGenerator(ScriptedGenerator(["ok"]), lambda: order.append("gpu"))
    assert generator.generate([]) == "ok"
    generator.generate_streaming([], order.append)
    assert order == ["gpu", "gpu", "ok"]


# --- A aba no Streamlit -------------------------------------------------------------------------

def test_clues_are_marked_and_model_text_is_never_html():
    message = Message(SCAMMER, "<b>Pague</b> em a.pt/x&y", clues=(Clue(CLUE_LINK, "a.pt/x&y"),))
    page = app_bait.message_html(message)
    assert "<mark>a.pt/x&amp;y</mark>" in page and "&lt;b&gt;Pague" in page and "<a " not in page


@pytest.fixture
def bait_app(monkeypatch):
    st.cache_resource.clear()
    scammer = ScriptedGenerator(["Pague em ctt-reenvios.com/pt", "Ligue 912384765"])
    victim = ScriptedGenerator(["Ai filho"])
    monkeypatch.setattr(SmsAnalyser, "from_disk",
                        classmethod(lambda cls: cls(FraudAnswerGenerator(), ChunkSearcher([EXCERPT]))))
    monkeypatch.setattr("core.bait.build_scammer_generator", lambda: scammer)
    monkeypatch.setattr("core.bait.build_victim_generator", lambda: victim)
    monkeypatch.setattr(app_bait, "READ_MESSAGE_SECONDS", 0)
    monkeypatch.setattr(app_bait, "read_then_scroll_up", lambda slot, step: None)
    return AppTest.from_file(str(config.ROOT / "app.py"))


def test_a_conversation_goes_from_setup_to_result_and_back(bait_app):
    bait_app.session_state["mode"] = "Albertina"
    page = bait_app.run()
    page.button(key="bait_start").click().run()
    assert not page.exception and not page.error
    assert page.session_state["bait_screen"] == "done"
    assert page.session_state["bait_result"].turns == config.BAIT_DEFAULT_TURNS
    page.button(key="bait_back").click().run()
    assert page.session_state["bait_screen"] == "setup"


def test_a_fraudulent_report_hands_the_sms_over_to_albertina(bait_app):
    page = bait_app.run()
    page.text_area(key="sms").input("CTT: pague em ctt-taxa.cfd/pt")
    page.button(key="analisar").click().run()
    page.button(key="para_albertina").click().run()
    assert not page.exception and not page.error
    assert page.session_state["mode"] == "Albertina"
    assert page.session_state["bait_result"].messages[0].text == "CTT: pague em ctt-taxa.cfd/pt"
