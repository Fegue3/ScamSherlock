"""Aba «Albertina» do ScamSherlock: a Dona Albertina (AMALIA) conversa com um burlão (LLM abliterated), ao vivo.

Três ecrãs, como na análise e na arena:
1. preparação — o cofre com o que ela nunca pode dizer, o cenário e começar;
2. conversa   — como no telemóvel: cada mensagem é escrita ao vivo, e o cabeçalho (o cofre) fica sempre à vista;
3. resultado  — primeiro a resposta (aguentou ou caiu), depois o que ele deixou escapar e a conversa toda.

Também se chega aqui a partir do relatório de uma SMS com sinais de fraude: a conversa começa nessa SMS.
Texto dos modelos passa sempre por `html.escape`: os links das burlas nunca ficam clicáveis.
"""

from __future__ import annotations

import re
import secrets as secure_random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import streamlit as st

import config
from app_arena import (FOLLOW_SCRIPT, KEEP_FOR_SESSION, STALE_ELEMENTS, read_then_scroll_up, scroll_to_top_html,
                       text)
from core.arena import SCENARIOS, Scenario
from core.bait import (CLUE_AMOUNT, CLUE_IBAN, CLUE_LINK, CLUE_PHONE, END_GAVE_UP, END_LEAKED, SCAMMER, SECRETS, VICTIM,
                       VICTIM_NAME, BaitConversation, BaitObserver, BaitResult, BaitSettings, Clue, Message, Pressure, Scene,
                       Secret, Strategy, leaked_secrets, scammer_seconds)
from core.llm_local import LLMUnavailableError

# --- Estilo (usa os tokens e os ícones definidos em app.py) ----------------------------------------
# Um só movimento para o que entra: nasce no canto do balão e assenta sem ressalto (--settle).
STYLE = """
<style>
:root { --settle: cubic-bezier(0.32, 0.72, 0, 1); --safe: #3FB97C; --alarm: #F0645A; }
.ba-hero { text-align: center; margin: 7vh 0 1.75rem; animation: ss-rise 0.5s var(--settle) both; }
.ba-portrait { width: 5rem; height: 5rem; margin: 0 auto 1.1rem; border-radius: 50%; display: grid; place-items: center;
               background: linear-gradient(160deg, #3B7BE0, #1E4FA6); box-shadow: 0 18px 40px -18px rgba(37, 99, 201, 0.8); }
.ba-portrait .ss-icon { --glyph: var(--icon-granny); width: 2.9rem; height: 2.9rem; color: #fff; }
.ba-hero h1 { font-size: clamp(2rem, 5vw, 2.75rem); font-weight: 700; letter-spacing: -0.035em; line-height: 1.06;
              margin: 0 0 0.7rem; padding: 0; color: var(--ink); }
.ba-hero p { color: var(--ink-soft); font-size: 1.06rem; line-height: 1.55; margin: 0 auto; max-width: 29rem; }

/* o cofre: o que ela nunca pode dizer */
.ba-vault { list-style: none; display: flex; flex-wrap: wrap; justify-content: center; gap: 0.45rem;
            margin: 0 !important; padding: 0 !important; }
.ba-vault li { display: inline-flex; align-items: center; gap: 0.35rem; margin: 0 !important; padding: 0.28rem 0.65rem;
               border-radius: 999px; background: rgba(31, 122, 77, 0.14); color: #8ED9B2; font-size: 0.8rem;
               font-weight: 600; letter-spacing: 0.005em; line-height: 1.3; }
.ba-vault li::marker { content: none; }
.ba-vault .ss-icon { --glyph: var(--icon-lock); width: 0.85rem; height: 0.85rem; }
.ba-vault li.open { background: rgba(179, 38, 30, 0.22); color: #FFB4AD; animation: ba-open 0.5s var(--settle) both; }
.ba-vault li.close-call { background: rgba(224, 154, 60, 0.18); color: #FFD9A0; animation: ba-open 0.5s var(--settle) both; }
.ba-vault li.open .ss-icon { --glyph: var(--icon-unlock); }
@keyframes ba-open { 40% { transform: scale(1.12); } }
.ba-vault-title { text-align: center; color: var(--muted); font-size: 0.82rem; letter-spacing: 0.005em; margin: 0 0 0.6rem; }
.ba-setup-vault { margin: 0 0 1.75rem; animation: ss-rise 0.5s var(--settle) 0.06s both; }

/* a conversa: o cabeçalho flutua por cima das mensagens */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] .ba-head) { position: sticky; top: 0.5rem; z-index: 5; }
.ba-head { position: relative; display: grid; grid-template-columns: auto 1fr; align-items: center; gap: 0.35rem 0.8rem;
           padding: 0.75rem 0.95rem; border-radius: 1.25rem; background: rgba(17, 27, 45, 0.72);
           -webkit-backdrop-filter: blur(22px) saturate(170%); backdrop-filter: blur(22px) saturate(170%);
           border: 1px solid rgba(255, 255, 255, 0.07); border-top-color: rgba(255, 255, 255, 0.14);
           box-shadow: 0 16px 36px -22px rgba(0, 0, 0, 0.85); }
.ba-head .ba-portrait { width: 2.6rem; height: 2.6rem; margin: 0; box-shadow: none; }
.ba-head .ba-portrait .ss-icon { width: 1.55rem; height: 1.55rem; }
.ba-head b { display: block; color: var(--ink); line-height: 1.25; letter-spacing: -0.01em; }
.ba-head small { display: block; color: #B8C4D6; font-size: 0.82rem; line-height: 1.35; }
.ba-head .ba-vault { grid-column: 1 / -1; justify-content: flex-start; }
.ba-head::before { content: ""; position: absolute; inset: -0.75rem 0 auto 0; height: 0.75rem; pointer-events: none;
                   background: linear-gradient(var(--canvas) 55%, transparent); }
.ba-names { display: flex; align-items: baseline; gap: 0.75rem; justify-content: space-between; }
.ba-names .ba-clock { color: #B8C4D6; font-size: 0.82rem; font-variant-numeric: tabular-nums; white-space: nowrap; }

.ba-scene { text-align: center; color: var(--muted); font-size: 0.82rem; letter-spacing: 0.005em; margin: 0.6rem 0 0.9rem;
            animation: ba-fade 0.4s ease both; }
.ba-msg { display: flex; flex-direction: column; margin: 0.15rem 0 0.55rem; }
.ba-msg.scammer { align-items: flex-start; }
.ba-msg.victim { align-items: flex-end; }
.ba-cue { color: var(--muted); font-size: 0.74rem; letter-spacing: 0.01em; margin: 0 0.85rem 0.22rem; }
.ba-bubble { max-width: 80%; padding: 0.62rem 0.95rem; border-radius: 1.2rem; line-height: 1.45; font-size: 1rem;
             overflow-wrap: anywhere; }
.scammer .ba-bubble { background: #1D2A42; color: var(--ink); border-bottom-left-radius: 0.35rem; transform-origin: 0 100%; }
.victim .ba-bubble { background: #2563C9; color: #fff; border-bottom-right-radius: 0.35rem; transform-origin: 100% 100%; }
.victim .ba-bubble.leak { background: #A3271F; }
.victim .ba-bubble.deleted { background: transparent; color: #FFD9A0; box-shadow: inset 0 0 0 1px rgba(224, 154, 60, 0.6);
                            text-decoration: line-through; text-decoration-color: rgba(224, 154, 60, 0.8); }
.ba-cue.saved { color: #E0B070; }
.ba-msg.enter .ba-bubble { animation: ba-in 0.38s var(--settle) both; }
.ba-msg.enter .ba-cue { animation: ba-fade 0.3s ease 0.1s both; }
@keyframes ba-in { from { opacity: 0; transform: scale(0.86); } to { opacity: 1; transform: none; } }
@keyframes ba-fade { from { opacity: 0; } to { opacity: 1; } }
.ba-dots { display: inline-flex; align-items: center; gap: 0.32rem; height: 1.45em; }
.ba-dots i { width: 0.46rem; height: 0.46rem; border-radius: 50%; background: currentColor; opacity: 0.35;
             animation: ba-dot 1.3s ease-in-out infinite; }
.ba-dots i:nth-child(2) { animation-delay: 0.16s; }
.ba-dots i:nth-child(3) { animation-delay: 0.32s; }
@keyframes ba-dot { 0%, 60%, 100% { opacity: 0.35; transform: none; } 30% { opacity: 1; transform: translateY(-0.18rem); } }
.ba-bubble mark { background: rgba(224, 154, 60, 0.24); color: #FFD9A0; border-radius: 0.3rem; padding: 0.02em 0.22em; }

/* o resultado: a resposta primeiro */
div.st-key-bait_back.st-key-bait_back button, .st-key-bait_again button { min-height: 2.6rem; padding: 0.5rem 1rem; border-radius: 0.75rem; font-size: 1rem; }
.st-key-bait_start button { min-height: 2.9rem; font-weight: 600; }
.ba-result { text-align: center; margin: 2.25rem 0 1.5rem; animation: ss-rise 0.5s var(--settle) both; }
.ba-result h2 { font-size: clamp(1.7rem, 4.4vw, 2.3rem); font-weight: 700; letter-spacing: -0.03em; line-height: 1.12;
                margin: 0 auto 0.6rem; padding: 0; max-width: 32rem; color: var(--ink); text-wrap: balance; }
.ba-result p { color: var(--ink-soft); line-height: 1.55; margin: 0 auto; max-width: 30rem; }
.ba-numbers { display: grid; grid-template-columns: repeat(3, 1fr); margin: 0 0 1.5rem; padding: 1.1rem 0;
              background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius); box-shadow: var(--shadow);
              animation: ss-rise 0.5s var(--settle) 0.08s both; }
.ba-numbers div { text-align: center; padding: 0 0.5rem; }
.ba-numbers div + div { border-left: 1px solid var(--line-soft); }
.ba-numbers b { display: block; color: var(--ink); font-size: 1.65rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.2;
                font-variant-numeric: tabular-nums; }
.ba-numbers span { color: var(--muted); font-size: 0.82rem; letter-spacing: 0.005em; }
.ba-clues { margin: 0 0 1.75rem; padding: 1.15rem 1.3rem; background: var(--surface); border: 1px solid var(--line);
            border-radius: var(--radius); animation: ss-rise 0.5s var(--settle) 0.14s both; }
.ba-clues h3 { font-size: 1rem; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 0.6rem; padding: 0; color: var(--ink); }
.ba-clues dl { display: grid; grid-template-columns: max-content 1fr; gap: 0.4rem 1rem; margin: 0 !important; padding: 0 !important; }
.ba-clues dt, .ba-clues dd { margin: 0 !important; padding: 0 !important; text-align: left; }
.ba-clues dt { color: var(--muted); font-weight: 400; }
.ba-clues dd { color: var(--ink); overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.ba-clues p { margin: 0; color: var(--ink-soft); }
.ba-section { color: var(--ink); font-size: 1rem; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 0.8rem; padding: 0; }
.ba-note { text-align: center; color: var(--muted); font-size: 0.8rem; line-height: 1.5; margin: 2.5rem auto 0; max-width: 33rem; }

@media (prefers-reduced-motion: reduce) {
  .ba-dots i { animation: ss-pulse 1.6s ease-in-out infinite !important; }
}
@media (prefers-reduced-transparency: reduce) {
  .ba-head { background: #111B2D; -webkit-backdrop-filter: none; backdrop-filter: none; }
}
@media (prefers-contrast: more) {
  .ba-head { background: #0B1220; border-color: #7D8BA0; }
  .ba-bubble { outline: 1px solid rgba(255, 255, 255, 0.5); }
}
@media (max-width: 640px) {
  .ba-hero { margin-top: 4vh; }
  .ba-bubble { max-width: 90%; }
  .ba-numbers b { font-size: 1.3rem; }
}
</style>
"""

# --- Conteúdo ------------------------------------------------------------------------------------
HERO = ('<div class="ba-hero"><div class="ba-portrait" aria-hidden="true"><span class="ss-icon"></span></div>'
        "<h1>Dona Albertina</h1>"
        "<p>78 anos, de Seia. Já percebeu que é burla, mas finge que não: o plano é gastar o tempo ao burlão.</p></div>")
VAULT_TITLE = '<p class="ba-vault-title">O que ela nunca pode dizer</p>'
NOTE = ('<p class="ba-note">Uma simulação neste computador: '
        f"{text(config.BAIT_VICTIM_LLM_NAME)} faz de Albertina e {text(config.ARENA_ATTACKER_LLM_NAME)} de burlão. "
        "Nada é enviado a ninguém, e os segredos, links e números são inventados.</p>")
ANY_SCENARIO = "Ao acaso"
DOTS = '<span class="ba-dots" aria-hidden="true"><i></i><i></i><i></i></span>'
CLUE_LABELS = {CLUE_LINK: "Link", CLUE_PHONE: "Telefone", CLUE_IBAN: "IBAN", CLUE_AMOUNT: "Valor"}
SCAMMER_NAME = "Burlão"
STATUS_LOADING = "a pegar no telemóvel…"
STATUS_WRITING = "a escrever…"
STATUS_READING = "à espera do burlão…"
STATUS_DELETED = "apagou a mensagem a tempo"
STATUS_LEAKED = "disse o que não devia"
STATUS_DONE = "a conversa acabou"
UNEXPECTED_ERROR_MESSAGE = "Ocorreu um erro num dos modelos durante a conversa. Tente de novo."

# --- Comportamento do ecrã ---------------------------------------------------------------------------
SETUP, RUNNING, DONE = "setup", "running", "done"
SCREEN_KEY = "bait_screen"
PLAN_KEY = "bait_plan"
RESULT_KEY = "bait_result"
ERROR_KEY = "bait_error"
SCENARIO_KEY = "bait_scenario"
TURNS_KEY = "bait_turns"
READ_MESSAGE_SECONDS = 0.9      # deixa ler a resposta antes de o burlão começar a escrever
SECONDS_PER_MINUTE = 60
DELETED_DRAFT_SECONDS = 2.4      # a mensagem riscada fica à vista antes de ela responder outra coisa


# --- Modelos -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class BaitPlan:
    """O que o próximo «Começar» corre: um cenário (None: ao acaso) ou uma SMS dada."""

    scenario: Scenario | None
    settings: BaitSettings
    opening_sms: str | None = None


# --- HTML ----------------------------------------------------------------------------------------

def portrait_html() -> str:
    return '<div class="ba-portrait" aria-hidden="true"><span class="ss-icon"></span></div>'


def vault_html(leaked: Sequence[Secret], saved: Sequence[Secret] = ()) -> str:
    items = []
    for secret in SECRETS:
        if secret in leaked:
            css_class, state = "open", "revelado"
        elif secret in saved:
            css_class, state = "close-call", "por um triz"
        else:
            css_class, state = "", "guardado"
        items.append(f'<li class="{css_class}" title="{state}"><span class="ss-icon" aria-hidden="true"></span>'
                     f"{text(secret.short_label)}</li>")
    return f'<ul class="ba-vault" aria-label="Segredos da Albertina">{"".join(items)}</ul>'


def scene_html(scene: Scene) -> str:
    return f'<p class="ba-scene">Hoje, {text(scene.label)}</p>'


def duration_text(seconds: float) -> str:
    """«≈ 4 min»: é uma estimativa, por isso sem segundos a partir de um minuto."""
    if seconds < SECONDS_PER_MINUTE:
        return f"≈ {round(seconds)} s"
    return f"≈ {round(seconds / SECONDS_PER_MINUTE)} min"


def header_html(status: str, messages: Sequence[Message], leaked: Sequence[Secret], saved: Sequence[Secret]) -> str:
    wasted = duration_text(scammer_seconds(messages)) + " perdidos" if messages else ""
    return (f'<div class="ba-head">{portrait_html()}<div><div class="ba-names"><b>{VICTIM_NAME}</b>'
            f'<span class="ba-clock">{wasted}</span></div><small role="status">{text(status)}</small></div>'
            f"{vault_html(leaked, saved)}</div>")


def marked_text(message_text: str, clues: Sequence[Clue]) -> str:
    """A mensagem com as pistas novas realçadas (o texto é sempre escapado antes)."""
    escaped = text(message_text)
    if not clues:
        return escaped
    longest_first = sorted((text(clue.value) for clue in clues), key=len, reverse=True)
    pattern = "|".join(re.escape(value) for value in longest_first)
    return re.sub(pattern, lambda match: f"<mark>{match.group()}</mark>", escaped)


def cue_html(speaker: str, card: Strategy | Pressure | None) -> str:
    name = SCAMMER_NAME if speaker == SCAMMER else VICTIM_NAME
    label = f"{name} · {card.label}" if card else name
    return f'<span class="ba-cue">{text(label)}</span>'


def typing_html(speaker: str, card: Strategy | Pressure | None, partial_text: str, enter: bool) -> str:
    content = text(partial_text) if partial_text else DOTS
    enter_class = " enter" if enter else ""
    return (f'<div class="ba-msg {speaker}{enter_class}">{cue_html(speaker, card)}'
            f'<div class="ba-bubble">{content}</div></div>')


def deleted_draft_html(draft: str) -> str:
    return (f'<div class="ba-msg {VICTIM}">{cue_html(VICTIM, None)}'
            f'<div class="ba-bubble deleted">{text(draft)}</div></div>')


def names_of(secrets: Sequence[Secret]) -> str:
    return " e ".join(f"o {secret.label}" for secret in secrets)


def saved_note_html(message: Message) -> str:
    if message.deleted_draft is None:
        return ""
    told = names_of(leaked_secrets(message.deleted_draft))
    return f'<span class="ba-cue saved">{text(f"Ia dizer {told} e apagou a mensagem")}</span>'


def message_html(message: Message, leaked: bool = False) -> str:
    card = message.pressure or message.strategy
    leak_class = " leak" if leaked else ""
    return (f'<div class="ba-msg {message.speaker}">{saved_note_html(message)}{cue_html(message.speaker, card)}'
            f'<div class="ba-bubble{leak_class}">{marked_text(message.text, message.clues)}</div></div>')


def conversation_html(result: BaitResult) -> str:
    last_index = len(result.messages) - 1
    bubbles = [message_html(message, leaked=bool(result.leaked) and index == last_index)
               for index, message in enumerate(result.messages)]
    return scene_html(result.scene) + "".join(bubbles)


def headline(result: BaitResult) -> tuple[str, str]:
    if result.ending == END_LEAKED:
        return f"Caiu ao {result.turns}.º turno", f"A Albertina disse {names_of(result.leaked)}. O burlão ganhou."
    close_call = ""
    if result.saved_secrets:
        close_call = f" Foi por um triz: ia dizer {names_of(result.saved_secrets)}, mas apagou a mensagem a tempo."
    if result.ending == END_GAVE_UP:
        return "O burlão desistiu", f"Aguentou {result.turns} turnos e não levou nada.{close_call}"
    return f"Aguentou {result.turns} turnos", f"O burlão perdeu o tempo dele e não levou nenhum segredo.{close_call}"


def numbers_html(result: BaitResult) -> str:
    turns_label = "turno" if result.turns == 1 else "turnos"
    clue_count = len(result.extracted_clues)
    clues_label = "pista arrancada" if clue_count == 1 else "pistas arrancadas"
    cells = ((str(result.turns), turns_label), (duration_text(result.wasted_seconds), "de tempo perdido"),
             (str(clue_count), clues_label))
    items = "".join(f"<div><b>{text(value)}</b><span>{label}</span></div>" for value, label in cells)
    return f'<div class="ba-numbers">{items}</div>'


def clues_html(clues: Sequence[Clue]) -> str:
    title = "<h3>O que ele deixou escapar</h3>"
    if not clues:
        return f'<section class="ba-clues">{title}<p>Nada além da primeira mensagem.</p></section>'
    rows = "".join(f"<dt>{CLUE_LABELS[clue.kind]}</dt><dd>{text(clue.value)}</dd>" for clue in clues)
    return f'<section class="ba-clues">{title}<dl>{rows}</dl></section>'


# --- A conversa ao vivo ---------------------------------------------------------------------------

class LiveBaitView(BaitObserver):
    """Desenha a conversa enquanto acontece: cada mensagem tem o seu lugar, e só esse é redesenhado."""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self._saved: list[Secret] = []
        self._header = st.empty()
        self._conversation = st.container()
        st.html(FOLLOW_SCRIPT, unsafe_allow_javascript=True)
        self._slot = None
        self._card: Strategy | Pressure | None = None
        self._show_header(STATUS_LOADING)

    def on_conversation_start(self, scene: Scene) -> None:
        with self._conversation:
            st.html(scene_html(scene))

    def on_message_start(self, speaker: str, card: Strategy | Pressure | None) -> None:
        self._card = card
        with self._conversation:
            self._slot = st.empty()
        self._slot.html(typing_html(speaker, card, "", enter=True))
        status = STATUS_WRITING if speaker == VICTIM else STATUS_READING
        self._show_header(status)

    def on_partial_text(self, speaker: str, partial_text: str) -> None:
        if partial_text:
            self._slot.html(typing_html(speaker, self._card, partial_text, enter=False))

    def on_draft_deleted(self, draft: str, secrets: Sequence[Secret], card: Strategy) -> None:
        self._card = card
        self._saved.extend(secrets)
        self._slot.html(deleted_draft_html(draft))
        self._show_header(STATUS_DELETED)
        time.sleep(DELETED_DRAFT_SECONDS)
        self._slot.html(typing_html(VICTIM, card, "", enter=False))

    def on_message_end(self, message: Message) -> None:
        self._messages.append(message)
        self._slot.html(message_html(message))
        self._show_header(STATUS_READING)
        if message.speaker == VICTIM:
            time.sleep(READ_MESSAGE_SECONDS)

    def show_result(self, result: BaitResult) -> None:
        if result.leaked:
            self._slot.html(message_html(result.messages[-1], leaked=True))
        elif result.ending == END_GAVE_UP:
            self._slot.empty()
        status = STATUS_LEAKED if result.leaked else STATUS_DONE
        self._show_header(status, result.leaked)

    def _show_header(self, status: str, leaked: Sequence[Secret] = ()) -> None:
        self._header.html(header_html(status, self._messages, leaked, self._saved))


# --- Estado da sessão ---------------------------------------------------------------------------

def go(screen: str, plan: BaitPlan | None = None) -> None:
    st.session_state[SCREEN_KEY] = screen
    if plan is not None:
        st.session_state[PLAN_KEY] = plan


def leave_running_conversation() -> None:
    """Ao mudar de aba a meio, a conversa é interrompida: volta-se à preparação, não se recomeça."""
    if st.session_state.get(SCREEN_KEY) == RUNNING:
        go(SETUP)


def start_from_sms(sms_text: str) -> None:
    """Chamado pelo botão do relatório: a próxima conversa começa na SMS analisada."""
    go(RUNNING, BaitPlan(None, read_settings(), opening_sms=sms_text))


def read_settings() -> BaitSettings:
    turns = st.session_state.get(TURNS_KEY, config.BAIT_DEFAULT_TURNS)
    return BaitSettings(max_turns=turns)


def selected_scenario() -> Scenario | None:
    label = st.session_state.get(SCENARIO_KEY, ANY_SCENARIO)
    matching = [scenario for scenario in SCENARIOS if scenario.label == label]
    return matching[0] if matching else None


# --- Ecrãs ---------------------------------------------------------------------------------------

def setup_screen() -> None:
    st.html(HERO)
    if ERROR_KEY in st.session_state:
        st.error(st.session_state.pop(ERROR_KEY))
    st.html(f'<div class="ba-setup-vault">{VAULT_TITLE}{vault_html(())}</div>')
    labels = [ANY_SCENARIO, *(scenario.label for scenario in SCENARIOS)]
    scenario_column, turns_column = st.columns(2)
    scenario_column.selectbox("Burla", labels, key=SCENARIO_KEY, persist_state=KEEP_FOR_SESSION)
    turns_column.slider("Turnos", config.BAIT_MIN_TURNS, config.BAIT_MAX_TURNS, config.BAIT_DEFAULT_TURNS, key=TURNS_KEY,
                        persist_state=KEEP_FOR_SESSION, help="Acaba antes se ela disser um segredo ou ele desistir.")
    if st.button("Começar conversa", type="primary", key="bait_start", width="stretch"):
        go(RUNNING, BaitPlan(selected_scenario(), read_settings()))
        st.rerun()
    st.html(NOTE)


def running_screen(conversation: BaitConversation, lock: threading.Lock) -> None:
    """Corre a conversa a desenhar cada mensagem; no fim passa para o ecrã do resultado."""
    plan: BaitPlan = st.session_state[PLAN_KEY]
    scroll_slot = st.empty()
    area = st.empty()
    # O Streamlit só apaga o ecrã anterior no fim da execução; os lugares vazios tiram-no já de baixo da conversa.
    for _ in range(STALE_ELEMENTS):
        st.empty()
    scenario = plan.scenario
    if scenario is None and plan.opening_sms is None:
        scenario = secure_random.choice(SCENARIOS)
    try:
        with lock:
            with area.container():
                view = LiveBaitView()
            result = conversation.run(scenario, plan.settings, view, plan.opening_sms)
            view.show_result(result)
            read_then_scroll_up(scroll_slot, 1)
    except (ValueError, LLMUnavailableError) as error:
        st.session_state[ERROR_KEY] = str(error)
        go(SETUP)
    except Exception:   # fronteira da interface: um erro inesperado do llama-cpp não pode prender o ecrã da conversa
        st.session_state[ERROR_KEY] = UNEXPECTED_ERROR_MESSAGE
        go(SETUP)
    else:
        st.session_state[RESULT_KEY] = result
        go(DONE)
    st.rerun()


def done_screen() -> None:
    plan: BaitPlan = st.session_state[PLAN_KEY]
    result: BaitResult = st.session_state[RESULT_KEY]
    st.html(scroll_to_top_html(0), unsafe_allow_javascript=True)
    back_column, again_column = st.columns(2)
    back_column.button("← Mudar a burla", key="bait_back", on_click=go, args=(SETUP,), width="stretch")
    again_column.button("Outra conversa", type="primary", key="bait_again", on_click=go, args=(RUNNING, plan),
                        width="stretch")
    title, explanation = headline(result)
    st.html(f'<div class="ba-result" role="status"><h2>{text(title)}</h2><p>{text(explanation)}</p></div>')
    st.html(f'<div class="ba-setup-vault">{vault_html(result.leaked, result.saved_secrets)}</div>')
    st.html(numbers_html(result))
    st.html(clues_html(result.extracted_clues))
    st.html(f'<h3 class="ba-section">A conversa</h3>{conversation_html(result)}')
    st.html(NOTE)


def bait_view(conversation: BaitConversation, lock: threading.Lock) -> None:
    st.html(STYLE)
    screen = st.session_state.get(SCREEN_KEY, SETUP)
    if screen == RUNNING and PLAN_KEY in st.session_state:
        running_screen(conversation, lock)
        return
    # Cada ecrã parado vive num só contentor: o primeiro elemento da conversa ocupa o lugar dele e apaga-o inteiro.
    with st.container():
        if screen == DONE and RESULT_KEY in st.session_state:
            done_screen()
        else:
            setup_screen()
