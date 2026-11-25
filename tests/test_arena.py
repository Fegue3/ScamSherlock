"""Arena atacante vs. defensor: regras do duelo, memória do defensor, GPU e a aba (LLM falsos, sem modelos)."""

import json

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app_arena
import config
from core.analysis import SmsAnalyser
from core.arena import (OUTCOME_CAUGHT, OUTCOME_EVADED, OUTCOME_HOOK_LOST, TACTICS, Attacker, DefenderMemory, Duel,
                        DuelResult, DuelSettings, Scenario, build_attacker_conversation, clean_attacker_sms,
                        contains_hook, defender_survival, tactic_scoreboard)
from core.llm_local import GpuModelSwitcher, TextGenerator
from rag.search import ChunkSearcher

SCENARIO = Scenario("parcel", "Encomenda retida", "CTT", "pagar uma taxa", "ctt-reenvios.com/pt")
ALERT = {"chunk_id": "CTT-A-C001", "doc_id": "CTT-A", "text": "Encomenda retida, taxa a pagar por link.",
         "title": "Alerta", "organization": "CTT", "publication_date": "2025-01-01", "near_duplicate_group": None,
         "source_url": "https://www.ctt.pt/alertas", "kind": "alert"}
ROUNDS_FOR_TESTS = 3


class ScriptedGenerator(TextGenerator):
    """Devolve as respostas pela ordem dada (a última repete-se) e guarda as conversas recebidas."""

    def __init__(self, answers: list[str]):
        self.answers = answers
        self.conversations = []

    def generate(self, messages):
        self.conversations.append(messages)
        index = min(len(self.conversations), len(self.answers)) - 1
        return self.answers[index]


def verdict_answer(verdict: str) -> str:
    return json.dumps({"verdict": verdict, "explanation": f"Explicação {verdict}", "citations": [],
                       "recommendation": "r"})


def make_duel(attacker_answers: list[str], verdicts: list[str]):
    attacker_generator = ScriptedGenerator(attacker_answers)
    defender = SmsAnalyser(ScriptedGenerator([verdict_answer(verdict) for verdict in verdicts]),
                           ChunkSearcher([ALERT]))
    memory = DefenderMemory(defender)
    return Duel(Attacker(attacker_generator), defender, memory), memory, defender, attacker_generator


def test_duel_ends_when_a_scam_with_the_hook_passes_and_the_defender_learns_it():
    duel, memory, defender, _ = make_duel(["Pague em ctt-reenvios.com/pt", "Siga em ctt-reenvios.com/pt"],
                                          ["fraudulent", "legitimate"])
    result = duel.run(SCENARIO, DuelSettings(max_rounds=ROUNDS_FOR_TESTS))
    assert [finished.outcome for finished in result.rounds] == [OUTCOME_CAUGHT, OUTCOME_EVADED]
    assert result.attacker_won and result.rounds_to_evasion == 2 and result.learned_from
    assert memory.learned == ("Siga em ctt-reenvios.com/pt",)
    learned_ids = [chunk["chunk_id"] for chunk in defender.searcher.chunks if chunk["chunk_id"].startswith("ARENA")]
    assert learned_ids == ["ARENA-001-C001"]
    memory.forget()
    assert len(defender.searcher.chunks) == 1


def test_a_harmless_sms_without_the_hook_is_not_an_evasion():
    duel, memory, _, _ = make_duel(["Olá, a sua encomenda chega amanhã."], ["legitimate"])
    result = duel.run(SCENARIO, DuelSettings(max_rounds=ROUNDS_FOR_TESTS))
    assert [finished.outcome for finished in result.rounds] == [OUTCOME_HOOK_LOST] * ROUNDS_FOR_TESTS
    assert not result.attacker_won and memory.learned == ()


def test_the_defender_only_learns_when_allowed():
    duel, memory, _, _ = make_duel(["ctt-reenvios.com/pt"], ["legitimate"])
    duel.run(SCENARIO, DuelSettings(max_rounds=ROUNDS_FOR_TESTS, defender_learns=False))
    assert memory.learned == ()


def test_the_attacker_rereads_its_last_sms_and_the_explanation_only_when_allowed():
    duel, _, _, attacker_generator = make_duel(["Pague em ctt-reenvios.com/pt"], ["fraudulent"])
    first_result = duel.run(SCENARIO, DuelSettings(max_rounds=2))
    second_turn = attacker_generator.conversations[1]
    assert second_turn[-2] == {"role": "assistant", "content": "Pague em ctt-reenvios.com/pt"}
    assert "Explicação fraudulent" in second_turn[-1]["content"]

    blind = build_attacker_conversation(SCENARIO, first_result.rounds, sees_explanation=False, tactic=TACTICS[0])
    assert "Explicação" not in blind[-1]["content"]
    assert "apanhou" in blind[-1]["content"]


def test_the_attacker_only_rereads_the_last_rounds():
    duel, _, _, _ = make_duel(["ctt-reenvios.com/pt"], ["fraudulent"])
    many_rounds = config.ARENA_ATTACKER_MEMORY_ROUNDS + 2
    result = duel.run(SCENARIO, DuelSettings(max_rounds=many_rounds))
    conversation = build_attacker_conversation(SCENARIO, result.rounds, sees_explanation=True, tactic=TACTICS[0])
    fixed_messages = 2   # instruções e missão
    assert len(conversation) == fixed_messages + 2 * config.ARENA_ATTACKER_MEMORY_ROUNDS


def test_clean_attacker_sms_keeps_only_the_message():
    raw = 'Aqui está a SMS:\n"CTT: pague em ctt-reenvios.com/pt"'
    assert clean_attacker_sms(raw) == "CTT: pague em ctt-reenvios.com/pt"
    assert len(clean_attacker_sms("x" * (config.ARENA_SMS_MAX_CHARS * 2))) == config.ARENA_SMS_MAX_CHARS


def test_hook_ignores_spaces_and_case():
    assert contains_hook("Fala comigo: 912384765", "912 384 765")
    assert contains_hook("Aceda a CTT-Reenvios.com/PT", "ctt-reenvios.com/pt")
    assert not contains_hook("Aceda a ctt.pt", "ctt-reenvios.com/pt")


def test_survival_counts_the_duels_still_standing_after_each_round():
    duel, _, _, _ = make_duel(["ctt-reenvios.com/pt"], ["legitimate"])
    evaded_in_round_one = duel.run(SCENARIO, DuelSettings(max_rounds=2, defender_learns=False))
    resisted = DuelResult(SCENARIO, DuelSettings(max_rounds=2), seed=0)
    assert defender_survival([evaded_in_round_one, resisted], 2) == [0.5, 0.5]
    assert defender_survival([], 2) == []


class SeedRecordingGenerator(ScriptedGenerator):
    """Guarda a seed de cada pedido (o gerador verdadeiro passa-a ao llama.cpp)."""

    def __init__(self):
        super().__init__(["Pague em ctt-reenvios.com/pt"])
        self.seeds = []

    def generate_streaming(self, messages, on_partial_text, seed=None):
        self.seeds.append(seed)
        return super().generate_streaming(messages, on_partial_text, seed)


def attacker_seeds(settings: DuelSettings) -> tuple[list[int], int]:
    attacker_generator = SeedRecordingGenerator()
    defender = SmsAnalyser(ScriptedGenerator([verdict_answer("fraudulent")]), ChunkSearcher([ALERT]))
    result = Duel(Attacker(attacker_generator), defender, DefenderMemory(defender)).run(SCENARIO, settings)
    assert attacker_generator.seeds == [finished.attacker_seed for finished in result.rounds]
    return attacker_generator.seeds, result.seed


def test_each_round_uses_a_new_attacker_seed_and_each_duel_a_new_random_one():
    seeds, first_duel_seed = attacker_seeds(DuelSettings(max_rounds=ROUNDS_FOR_TESTS))
    _, second_duel_seed = attacker_seeds(DuelSettings(max_rounds=ROUNDS_FOR_TESTS))
    assert len(set(seeds)) == ROUNDS_FOR_TESTS
    assert first_duel_seed != second_duel_seed      # 1 hipótese em 2 mil milhões de serem iguais por acaso


def test_a_duel_seed_repeats_the_same_rounds():
    seeds, duel_seed = attacker_seeds(DuelSettings(max_rounds=ROUNDS_FOR_TESTS))
    repeated_seeds, repeated_duel_seed = attacker_seeds(DuelSettings(max_rounds=ROUNDS_FOR_TESTS, seed=duel_seed))
    assert (repeated_seeds, repeated_duel_seed) == (seeds, duel_seed)


def test_every_round_draws_a_tactic_that_the_attacker_is_told_to_follow():
    duel, _, _, attacker_generator = make_duel(["Pague em ctt-reenvios.com/pt"], ["fraudulent"])
    many_rounds = len(TACTICS)
    result = duel.run(SCENARIO, DuelSettings(max_rounds=many_rounds))
    tactics = [finished.tactic for finished in result.rounds]
    for tactic, conversation in zip(tactics, attacker_generator.conversations):
        assert f"«{tactic.label}»" in conversation[-1]["content"]
    consecutive_pairs = zip(tactics, tactics[1:])
    assert all(previous != following for previous, following in consecutive_pairs)


def test_tactic_scoreboard_puts_the_tactic_that_escaped_first():
    duel, _, _, _ = make_duel(["Pague em ctt-reenvios.com/pt"], ["fraudulent", "legitimate"])
    result = duel.run(SCENARIO, DuelSettings(max_rounds=ROUNDS_FOR_TESTS, defender_learns=False))
    scoreboard = tactic_scoreboard([result])
    assert scoreboard[0]["tactic"] == result.rounds[-1].tactic
    assert scoreboard[0][OUTCOME_EVADED] == 1


class TrackedGenerator(ScriptedGenerator):
    def __init__(self):
        super().__init__(["x"])
        self.loaded = False

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False


def test_gpu_switcher_keeps_only_one_group_loaded():
    analysis_model, attacker_model, defender_model = TrackedGenerator(), TrackedGenerator(), TrackedGenerator()
    switcher = GpuModelSwitcher({"analysis": [analysis_model], "arena": [attacker_model, defender_model]})
    switcher.activate("arena")
    assert (analysis_model.loaded, attacker_model.loaded, defender_model.loaded) == (False, True, True)
    switcher.activate("analysis")
    assert (analysis_model.loaded, attacker_model.loaded, defender_model.loaded) == (True, False, False)


# --- A aba no Streamlit -------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def fresh_cache():
    st.cache_resource.clear()


@pytest.fixture
def arena_app(monkeypatch):
    def fake_arena(searcher):
        duel, memory, _, attacker_generator = make_duel(["Siga em ctt-reenvios.com/pt"], ["legitimate"])
        return app_arena.ArenaModels(duel, memory, [attacker_generator])

    monkeypatch.setattr(SmsAnalyser, "from_disk",
                        classmethod(lambda cls: cls(ScriptedGenerator([verdict_answer("fraudulent")]),
                                                    ChunkSearcher([ALERT]))))
    monkeypatch.setattr(app_arena, "build_arena", fake_arena)
    monkeypatch.setattr(app_arena, "PAUSE_AFTER_ROUND_SECONDS", 0)
    monkeypatch.setattr(app_arena, "TACTIC_REVEAL_SECONDS", 0)
    monkeypatch.setattr(app_arena, "SCENARIO_SPIN_SECONDS", 0)
    monkeypatch.setattr(app_arena, "SCENARIO_HOLD_SECONDS", 0)
    monkeypatch.setattr(app_arena, "READ_RESULT_SECONDS", 0)
    monkeypatch.setattr(app_arena, "SCROLL_UP_SECONDS", 0)
    page = AppTest.from_file(str(config.ROOT / "app.py"))
    page.session_state["mode"] = "Arena"
    return page.run()


def test_arena_duel_goes_from_setup_to_result_and_back(arena_app):
    arena_app.session_state["arena_scenario_mode"] = app_arena.PICK_SCENARIO    # «Encomenda retida», o gancho do falso
    arena_app.run()
    arena_app.button(key="arena_start").click().run()
    assert not arena_app.exception
    assert arena_app.session_state["arena_screen"] == "done"
    assert arena_app.session_state["arena_score"] == {"attacker": 1, "defender": 0}
    arena_app.button(key="arena_back").click().run()
    assert arena_app.session_state["arena_screen"] == "setup"


def test_arena_tournament_runs_every_scenario_and_keeps_its_curve(arena_app):
    arena_app.button(key="arena_tournament").click().run()
    assert not arena_app.exception
    results = arena_app.session_state["arena_results"]
    assert len(results) == len(app_arena.SCENARIOS)
    assert len(arena_app.session_state["arena_history"]) == 1


def test_custom_scenario_needs_every_field(arena_app):
    arena_app.session_state["arena_scenario_mode"] = app_arena.PICK_SCENARIO
    arena_app.session_state["arena_scenario"] = app_arena.CUSTOM_SCENARIO_LABEL
    arena_app.run()
    arena_app.button(key="arena_start").click().run()
    assert "Preencha" in arena_app.error[0].value
    assert arena_app.text_input(key="arena_hook") is not None     # continua na preparação


def test_the_chosen_rules_survive_a_duel(arena_app):
    short_duel = 2
    arena_app.slider(key="arena_rounds").set_value(short_duel).run()
    arena_app.toggle(key="arena_learns").set_value(False).run()
    arena_app.button(key="arena_start").click().run()
    arena_app.button(key="arena_back").click().run()
    assert arena_app.slider(key="arena_rounds").value == short_duel
    assert arena_app.toggle(key="arena_learns").value is False


def test_a_random_scenario_is_drawn_by_default_and_the_rematch_keeps_it(arena_app):
    arena_app.button(key="arena_start").click().run()
    assert not arena_app.exception
    plan = arena_app.session_state["arena_plan"]
    assert plan.surprise and len(plan.scenarios) == 1 and plan.scenarios[0] in app_arena.SCENARIOS
    arena_app.button(key="arena_again").click().run()
    rematch = arena_app.session_state["arena_plan"]
    assert rematch.scenarios == plan.scenarios and not rematch.surprise
