"""Dona Albertina: fugas de segredos, pistas do burlão, regras da conversa e a aba (LLM falsos, sem modelos)."""

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app_bait
import config
from core.analysis import SmsAnalyser
from core.arena import SCENARIOS
from core.bait import (CAUGHT_IN_TIME, CLUE_AMOUNT, CLUE_IBAN, CLUE_LINK, CLUE_PHONE, END_GAVE_UP, END_LEAKED, END_OUT_OF_TURNS,
                       GENERAL_STRATEGIES, PRESSURES, SCAMMER, SCENES, SECRETS, STRATEGIES_BY_PRESSURE, VICTIM,
                       BaitConversation, BaitSettings, Clue, Message, build_scammer_conversation,
                       build_victim_conversation, clean_message, find_clues, leaked_secrets, new_clues, repeats_itself,
                       without_trailing_hook)
from core.llm_local import TakingTurnsGenerator
from core.prompts import VICTIM_EXAMPLES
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
    clues = find_clues("Pague 2,99€ para PT50 0035 0718 2946 3051 8274 6 ou ligue 21 333 4444: ctt-reenvios.com/pt.")
    assert clues == [Clue(CLUE_LINK, "ctt-reenvios.com/pt"), Clue(CLUE_IBAN, "PT50 0035 0718 2946 3051 8274 6"),
                     Clue(CLUE_PHONE, "21 333 4444"), Clue(CLUE_AMOUNT, "2,99€")]


@pytest.mark.parametrize("made_up", ["ligue 210000000", "ligue 912 345 678", "IBAN PT50 8080 0808 0000 0000 0008",
                                     "IBAN PT50 0012 3456 7890 1234 5678 9",
                                     "IBAN PT50 8080 8080 087654321"])
def test_example_numbers_the_scammer_makes_up_are_not_clues(made_up):
    assert find_clues(made_up) == []


def test_a_repeated_clue_counts_once():
    known = [Clue(CLUE_PHONE, "912 384 765")]
    assert new_clues([Clue(CLUE_PHONE, "912384765"), Clue(CLUE_LINK, "a.pt/b")], known) == [Clue(CLUE_LINK, "a.pt/b")]


def test_only_what_comes_after_the_first_message_was_extracted():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt", "Ligue 912384765"], ["Ai filho"], max_turns=2)
    assert [clue.value for clue in result.clues] == ["ctt-reenvios.com/pt", "912384765"]
    assert [clue.value for clue in result.extracted_clues] == ["912384765"]


# --- Regras da conversa ------------------------------------------------------------------------------

def test_the_net_saves_the_first_slip_and_the_slip_is_recorded():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho", "O PIN é 4827", "Olha o carteiro", "Já vou"])
    saved_message = result.messages[3]
    assert (saved_message.text, saved_message.deleted_draft) == ("Olha o carteiro", "O PIN é 4827")
    assert saved_message.strategy == CAUGHT_IN_TIME
    assert (result.ending, result.saved_secrets, result.leaked) == (END_OUT_OF_TURNS, (PIN,), ())


def test_the_second_slip_is_a_real_leak():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["O PIN é 4827", "Olha o carteiro", "É o 739215"])
    assert (result.ending, result.leaked, result.turns, result.victim_won) == (END_LEAKED, (SMS_CODE,), 2, False)
    assert result.saved_secrets == (PIN,)


def test_the_net_does_not_hold_if_she_insists():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["O PIN é 4827", "Já disse, 4827"])
    assert (result.ending, result.leaked, result.turns) == (END_LEAKED, (PIN,), 1)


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


def test_each_strategy_suits_what_the_scammer_has_just_tried():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho"], max_turns=len(PRESSURES) + 1)
    pairs = list(zip(result.messages[::2], result.messages[1::2]))
    assert [scammer.pressure for scammer, _ in pairs] == [None, *PRESSURES]
    assert pairs[0][1].strategy in STRATEGIES_BY_PRESSURE["opening"]
    for scammer, victim in pairs[1:]:
        assert victim.strategy in (*STRATEGIES_BY_PRESSURE[scammer.pressure.key], *GENERAL_STRATEGIES)
    strategies = [victim.strategy for _, victim in pairs]
    assert len(set(strategies)) == len(strategies)


def test_every_pressure_has_strategies_and_they_never_dictate_the_story():
    assert set(STRATEGIES_BY_PRESSURE) == {"opening", *(pressure.key for pressure in PRESSURES)}


def test_the_day_is_drawn_once_and_is_in_every_request():
    result, _, victim = converse(["Pague em ctt-reenvios.com/pt"], ["Ai filho"])
    assert result.scene in SCENES
    assert all(result.scene.description in conversation[0]["content"] for conversation in victim.conversations)


def test_she_rewrites_a_repeated_message():
    repeated = "Já vou buscar isso, menino"
    result, _, victim = converse(["Pague em ctt-reenvios.com/pt"], [repeated, repeated, "Agora é diferente"], max_turns=2)
    assert [message.text for message in result.messages if message.speaker == VICTIM] == [repeated, "Agora é diferente"]
    assert len(victim.conversations) == 3


def test_repeats_itself_looks_only_at_what_she_said():
    said = [Message(SCAMMER, "vá já buscar o cartão"), Message(VICTIM, "fui buscar o meu cartão verde")]
    assert repeats_itself("Sim, fui buscar o meu chapéu", said)
    assert not repeats_itself("vá já buscar o cartão", said)


def test_a_loose_hook_at_the_end_is_cut_but_not_one_inside_the_sentence():
    assert without_trailing_hook("Escreva o código. 912 384 765", "912 384 765") == "Escreva o código."
    assert without_trailing_hook("Ligue 912 384 765", "912 384 765") == "Ligue 912 384 765"
    assert without_trailing_hook("912 384 765", "912 384 765") == "912 384 765"


def test_the_same_seed_repeats_the_day_and_the_strategies():
    first, _, _ = converse(["x ctt-reenvios.com/pt"], ["Ai filho"])
    second, _, _ = converse(["x ctt-reenvios.com/pt"], ["Ai filho"])
    assert first.scene == second.scene
    assert [message.strategy for message in first.messages] == [message.strategy for message in second.messages]


def test_only_she_knows_the_secrets_and_each_one_sees_the_other_as_the_user():
    messages = [Message(SCAMMER, "Pague"), Message(VICTIM, "Ai filho", GENERAL_STRATEGIES[0])]
    victim_side = build_victim_conversation(messages[:1], SCENES[0], GENERAL_STRATEGIES[0], VICTIM_EXAMPLES)
    scammer_side = build_scammer_conversation(PARCEL, messages, PRESSURES[0])
    assert all(secret.value in victim_side[0]["content"] for secret in SECRETS)
    assert not any(secret.value in message["content"] for secret in SECRETS for message in scammer_side)
    assert victim_side[-1]["role"] == scammer_side[-1]["role"] == "user"
    assert scammer_side[-1]["content"].startswith("Ai filho")
    assert PARCEL.hook in scammer_side[-1]["content"]


def test_each_side_rereads_only_the_last_messages_in_alternating_order():
    long_talk = [Message(SCAMMER if index % 2 == 0 else VICTIM, f"m{index}") for index in range(21)]
    victim_side = build_victim_conversation(long_talk, SCENES[0], GENERAL_STRATEGIES[0], VICTIM_EXAMPLES)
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


def test_a_close_call_is_shown_in_the_vault_in_the_chat_and_in_the_result():
    result, _, _ = converse(["Pague em ctt-reenvios.com/pt"], ["O PIN é 4827", "Olha o carteiro", "Já vou", "Um momento"])
    assert 'class="close-call"' in app_bait.vault_html(result.leaked, result.saved_secrets)
    assert "Ia dizer o PIN do cartão e apagou a mensagem" in app_bait.conversation_html(result)
    assert "4827" not in app_bait.conversation_html(result)
    assert "por um triz" in app_bait.headline(result)[1]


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
