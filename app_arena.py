"""Aba «Arena» do ScamSherlock: um atacante (LLM abliterated) contra o defensor (ScamSherlock), ao vivo.

Três ecrãs, como na análise:
1. preparação — escolher o cenário (ou inventar um), as rondas e as regras; ou correr o torneio com todos;
2. duelo ao vivo — o atacante escreve token a token, o defensor pesquisa e responde, cada ronda leva um carimbo;
3. resultado — quem ganhou, a conversa toda, revanche (o defensor pode ter aprendido) e, no torneio, o gráfico
   «o defensor ainda resiste na ronda N» de cada torneio desta sessão, para comparar antes/depois da memória.

As animações são CSS. Cada balão é um `st.empty()` próprio, para o texto que chega token a token só redesenhar
esse balão (redesenhar a conversa toda recomeçava as animações de entrada de todos os balões).
Texto vindo do atacante ou do defensor passa sempre por `html.escape`: os links das burlas nunca ficam clicáveis.
"""

from __future__ import annotations

import csv
import html
import io
import random
import secrets
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import altair as alt
import streamlit as st

import config
from core.analysis import STEP_GENERATED, STEP_RETRIEVED
from core.arena import (ArenaModels, build_arena, round_rows, LEARNED_ORGANIZATION, OUTCOME_CAUGHT, OUTCOME_DOUBT, OUTCOME_EVADED, OUTCOME_HOOK_LOST,
                        SCENARIOS, TACTICS, Attacker, DefenderMemory, Duel, DuelObserver, DuelResult, DuelSettings,
                        Round, Scenario, Tactic, defender_survival, tactic_scoreboard)
from core.llm_local import LLMUnavailableError

# --- Estilo (usa os tokens e os ícones definidos em app.py) ----------------------------------------
STYLE = """
<style>
.ar-hero { text-align: center; margin: 6vh 0 2rem; animation: ss-rise 0.6s var(--ease) both; }
.ar-hero h1 { font-size: clamp(1.8rem, 4.4vw, 2.5rem); font-weight: 700; letter-spacing: -0.035em; line-height: 1.1;
              margin: 0 0 0.7rem; padding: 0; color: var(--ink); }
.ar-hero p { color: var(--ink-soft); line-height: 1.55; margin: 0 auto; max-width: 32rem; }

/* os dois lutadores e o marcador */
.ar-versus { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 0.75rem; margin: 0 0 0.9rem; }
.ar-versus.ar-enter { animation: ss-rise 0.6s var(--ease) 0.06s both; }
.ar-fighter { --glow: rgba(91, 147, 224, 0.55); background: var(--surface); border: 1px solid var(--line);
              border-radius: var(--radius); padding: 0.9rem 1rem; display: flex; gap: 0.75rem; align-items: center;
              box-shadow: var(--shadow); transition: box-shadow 0.3s var(--ease), border-color 0.3s var(--ease); }
.ar-fighter.attacker { --glow: rgba(224, 103, 95, 0.55); border-color: rgba(179, 38, 30, 0.45); }
.ar-fighter.defender { border-color: rgba(37, 99, 201, 0.5); flex-direction: row-reverse; text-align: right; }
.ar-fighter.active { animation: ar-glow 1.4s ease-in-out infinite; }
@keyframes ar-glow { 50% { box-shadow: 0 0 0 1px var(--glow), 0 0 32px -4px var(--glow); } }
.ar-fighter b { display: block; color: var(--ink); line-height: 1.3; }
.ar-fighter small { display: block; color: var(--muted); font-size: 0.78rem; line-height: 1.35; }
.ar-avatar { flex: none; width: 2.5rem; height: 2.5rem; border-radius: 50%; display: grid; place-items: center; }
.attacker .ar-avatar { background: var(--fraud); }
.defender .ar-avatar { background: var(--primary); }
.ar-avatar .ss-icon { color: #fff; width: 1.2rem; height: 1.2rem; }
.attacker .ar-avatar .ss-icon { --glyph: var(--icon-sword); }
.defender .ar-avatar .ss-icon { --glyph: var(--icon-shield); }
.ar-vs { text-align: center; color: var(--muted); font-weight: 800; font-size: 0.75rem; letter-spacing: 0.12em; }
.ar-tally { display: block; color: var(--ink); font-size: 1.4rem; letter-spacing: 0; font-variant-numeric: tabular-nums; }
.ar-subtitle { text-align: center; color: var(--ink-soft); font-size: 0.9rem; margin: 0 0 0.4rem; }
.ar-subtitle b { color: var(--ink); }

/* uma bolinha por ronda, com a cor do resultado */
.ar-pips { display: flex; justify-content: center; gap: 0.5rem; margin: 0.3rem 0 0.4rem; }
.ar-pip { width: 0.7rem; height: 0.7rem; border-radius: 50%; border: 1.5px solid var(--line); }
.ar-pip.caught { background: var(--legit); border-color: var(--legit); animation: ss-pop 0.35s var(--ease) both; }
.ar-pip.doubt { background: var(--unsure); border-color: var(--unsure); animation: ss-pop 0.35s var(--ease) both; }
.ar-pip.evaded { background: var(--fraud); border-color: var(--fraud); animation: ss-pop 0.35s var(--ease) both; }
.ar-pip.hook_lost { background: var(--muted); border-color: var(--muted); animation: ss-pop 0.35s var(--ease) both; }
.ar-pip.active { border-color: var(--focus); animation: ar-beat 1s ease-in-out infinite; }
@keyframes ar-beat { 50% { transform: scale(1.4); background: rgba(91, 147, 224, 0.35); } }

/* a conversa */
.ar-round-label { display: flex; align-items: center; gap: 0.75rem; margin: 1.3rem 0 0.5rem; color: var(--muted);
                  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
.ar-round-label::before, .ar-round-label::after { content: ""; flex: 1; height: 1px; background: var(--line-soft); }
.ar-msg { display: flex; gap: 0.6rem; align-items: flex-end; margin: 0.45rem 0; }
.ar-msg.defender { flex-direction: row-reverse; }
.ar-msg .ar-avatar { width: 2rem; height: 2rem; }
.ar-msg .ar-avatar .ss-icon { width: 1rem; height: 1rem; }
.ar-bubble { position: relative; overflow: hidden; max-width: 82%; padding: 0.75rem 1rem; border-radius: 1.1rem;
             line-height: 1.55; white-space: pre-line; overflow-wrap: anywhere; }
.attacker .ar-bubble { background: #1A2234; border: 1px solid rgba(179, 38, 30, 0.35); border-bottom-left-radius: 0.3rem; color: var(--ink); }
.defender .ar-bubble { background: var(--surface); border: 1px solid rgba(37, 99, 201, 0.4); border-bottom-right-radius: 0.3rem; color: var(--ink-soft); }
.ar-who { display: block; font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 0.25rem; }
.attacker .ar-who { color: #E0675F; }
.defender .ar-who { color: var(--link); }
.ar-msg.attacker.ar-enter { animation: ar-from-left 0.45s var(--ease) both; }
.ar-msg.defender.ar-enter { animation: ar-from-right 0.45s var(--ease) both; }
@keyframes ar-from-left { from { opacity: 0; transform: translateX(-1.5rem) scale(0.96); } to { opacity: 1; transform: none; } }
@keyframes ar-from-right { from { opacity: 0; transform: translateX(1.5rem) scale(0.96); } to { opacity: 1; transform: none; } }
.ar-caret { display: inline-block; width: 0.5em; height: 1.05em; margin-left: 0.1em; vertical-align: -0.15em;
            background: #E0675F; animation: ar-blink 0.9s steps(1) infinite; }
@keyframes ar-blink { 50% { opacity: 0; } }
.ar-dots { display: inline-flex; gap: 0.3rem; padding: 0.35rem 0; }
.ar-dots i { width: 0.45rem; height: 0.45rem; border-radius: 50%; background: var(--muted); animation: ar-bounce 1.2s ease-in-out infinite; }
.ar-dots i:nth-child(2) { animation-delay: 0.15s; }
.ar-dots i:nth-child(3) { animation-delay: 0.3s; }
@keyframes ar-bounce { 0%, 60%, 100% { transform: none; opacity: 0.4; } 30% { transform: translateY(-0.3rem); opacity: 1; } }
.ar-bubble.thinking::after { content: ""; position: absolute; inset: 0; pointer-events: none;
  background: linear-gradient(90deg, transparent, rgba(91, 147, 224, 0.2), transparent); animation: ar-sweep 1.3s ease-in-out infinite; }
@keyframes ar-sweep { from { transform: translateX(-100%); } to { transform: translateX(100%); } }
.ar-status { display: block; font-size: 0.85rem; color: var(--muted); }
.ar-verdict { display: flex; align-items: center; gap: 0.55rem; flex-wrap: wrap; margin: 0.15rem 0 0.4rem; }
.ar-stamp { display: inline-block; padding: 0.15rem 0.55rem; border: 2px solid currentColor; border-radius: 0.4rem;
            font-size: 0.72rem; font-weight: 800; letter-spacing: 0.08em; text-transform: uppercase;
            transform: rotate(-4deg); animation: ar-stamp 0.5s cubic-bezier(0.2, 1.6, 0.4, 1) 0.1s both; }
@keyframes ar-stamp { from { opacity: 0; transform: rotate(-4deg) scale(2.2); } to { opacity: 1; transform: rotate(-4deg) scale(1); } }
.ar-stamp.caught { color: #3FB97C; }
.ar-stamp.doubt { color: #E09A3C; }
.ar-stamp.evaded { color: #F0645A; }
.ar-stamp.hook_lost { color: var(--muted); }
.ar-tag { font-size: 0.72rem; color: var(--link); border: 1px solid var(--line); border-radius: 999px; padding: 0.1rem 0.5rem; }

/* o fim do duelo */
.ar-banner { display: flex; gap: 1rem; align-items: center; margin: 1.5rem 0 0.75rem; padding: 1.1rem 1.3rem;
             border: 1px solid; border-radius: var(--radius); }
.ar-banner.attacker { background: var(--fraud-tint); border-color: rgba(179, 38, 30, 0.55);
                      animation: ss-rise 0.5s var(--ease) both, ar-shake 0.5s 0.5s both; }
.ar-banner.defender { background: rgba(37, 99, 201, 0.10); border-color: rgba(37, 99, 201, 0.55);
                      animation: ss-rise 0.5s var(--ease) both; }
.ar-banner .ar-avatar { width: 3rem; height: 3rem; animation: ss-pop 0.5s var(--ease) 0.15s both; }
.ar-banner.defender .ar-avatar { animation: ss-pop 0.5s var(--ease) 0.15s both, ar-ring 1.4s ease-out 0.6s 2; }
@keyframes ar-ring { from { box-shadow: 0 0 0 0 rgba(91, 147, 224, 0.6); } to { box-shadow: 0 0 0 1.2rem rgba(91, 147, 224, 0); } }
@keyframes ar-shake { 20% { transform: translateX(-6px); } 40% { transform: translateX(5px); } 60% { transform: translateX(-3px); } 80% { transform: translateX(2px); } }
.ar-banner h3 { margin: 0 0 0.15rem; padding: 0; font-size: 1.15rem; color: var(--ink); }
.ar-banner p { margin: 0; color: var(--ink-soft); line-height: 1.5; }

/* o torneio: um cenário por etiqueta */
.ar-strip { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.4rem; margin: 0 0 1rem; }
.ar-chip { font-size: 0.78rem; padding: 0.25rem 0.7rem; border: 1px solid var(--line); border-radius: 999px; color: var(--muted); }
.ar-chip.active { color: var(--ink); border-color: var(--focus); animation: ar-beat-chip 1.4s ease-in-out infinite; }
@keyframes ar-beat-chip { 50% { box-shadow: 0 0 0 3px rgba(91, 147, 224, 0.25); } }
.ar-chip.defender { color: #3FB97C; border-color: rgba(31, 122, 77, 0.6); animation: ss-pop 0.35s var(--ease) both; }
.ar-chip.attacker { color: #F0645A; border-color: rgba(179, 38, 30, 0.6); animation: ss-pop 0.35s var(--ease) both; }
.ar-loading { text-align: center; color: var(--ink-soft); margin: 14vh 0 0; animation: ss-rise 0.5s var(--ease) both; }
.ar-loading .ar-dots { justify-content: center; display: flex; margin-top: 0.75rem; }
/* o sorteio da tática: uma slot machine que pára na tática da ronda */
.ar-tactic { display: inline-flex; align-items: center; gap: 0.45rem; text-transform: none; letter-spacing: 0.02em;
             font-size: 0.8rem; font-weight: 600; color: var(--ink-soft); }
.ar-reel { --row: 1.7em; display: inline-block; height: var(--row); overflow: hidden; vertical-align: middle;
           padding: 0 0.6rem; border: 1px solid rgba(224, 103, 95, 0.55); border-radius: 0.45rem;
           background: rgba(179, 38, 30, 0.14); color: #F5A39C; }
.ar-reel-track { display: flex; flex-direction: column; }
.ar-reel-track span { height: var(--row); line-height: var(--row); white-space: nowrap; text-align: center; }
.ar-reel.spin .ar-reel-track { animation: ar-reel var(--spin) cubic-bezier(0.12, 0.75, 0.2, 1.02) both; }
.ar-reel.spin { animation: ar-land 0.45s var(--ease) var(--spin) both; }
@keyframes ar-reel { from { transform: translateY(0); } to { transform: translateY(calc(var(--row) * var(--stops) * -1)); } }
@keyframes ar-land { 50% { transform: scale(1.12); box-shadow: 0 0 18px -2px rgba(224, 103, 95, 0.7); } }
.ar-who .ar-who-tactic { color: var(--muted); font-weight: 600; letter-spacing: 0.02em; text-transform: none; }
.ar-mvp { display: flex; gap: 0.9rem; align-items: center; margin: 0.5rem 0 1rem; padding: 0.9rem 1.1rem;
          border: 1px dashed rgba(224, 103, 95, 0.55); border-radius: var(--radius); background: rgba(179, 38, 30, 0.07);
          animation: ss-rise 0.5s var(--ease) both; }
.ar-mvp b { color: var(--ink); }
.ar-mvp p { margin: 0; color: var(--ink-soft); line-height: 1.5; }
.ar-deck-title { margin: 0.5rem 0 0.4rem; color: var(--muted); font-size: 0.75rem; font-weight: 700;
                  letter-spacing: 0.08em; text-transform: uppercase; }
.ar-deck { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.25rem 0 0.5rem; }
.ar-deck span { font-size: 0.8rem; padding: 0.25rem 0.6rem; border-radius: 0.45rem; color: #F5A39C;
                border: 1px solid rgba(224, 103, 95, 0.45); background: rgba(179, 38, 30, 0.10); }
.ar-reveal { text-align: center; margin: 12vh 0 0; animation: ss-rise 0.4s var(--ease) both; }
.ar-reveal p { color: var(--muted); font-size: 0.75rem; font-weight: 700; letter-spacing: 0.12em;
               text-transform: uppercase; margin: 0 0 0.8rem; }
.ar-reveal .ar-reel { font-size: 1.6rem; font-weight: 700; padding: 0 1.1rem; border-radius: 0.7rem; }
.ar-reveal .ar-reveal-goal { max-width: 28rem; margin: 1rem auto 0; color: var(--ink-soft); font-size: 0.95rem;
                             font-weight: 400; letter-spacing: 0; text-transform: none;
                             animation: ss-rise 0.5s var(--ease) var(--spin) both; }
/* resultado do torneio: a resposta primeiro, com o número a contar */
/* o tipo «integer» vai entre os escapes 3c e 3e (os sinais menor/maior): o Streamlit limpa o HTML e um sinal menor
   verdadeiro aqui dentro estragava este estilo todo */
@property --count { syntax: "\\3cinteger\\3e"; inherits: false; initial-value: 0; }
.ar-result { text-align: center; margin: 2rem 0 1.25rem; animation: ss-rise 0.5s var(--ease) both; }
.ar-result h2 { font-size: clamp(1.5rem, 4vw, 2.1rem); font-weight: 700; letter-spacing: -0.03em; line-height: 1.15;
                margin: 0 0 0.5rem; padding: 0; color: var(--ink); }
.ar-result p { color: var(--ink-soft); margin: 0 0 1rem; }
.ar-count { --count: var(--target); counter-reset: resisted var(--count); color: #3FB97C;
            animation: ar-count 1.4s cubic-bezier(0.2, 0.8, 0.2, 1) 0.2s both; font-variant-numeric: tabular-nums; }
.ar-count::after { content: counter(resisted); }
@keyframes ar-count { from { --count: 0; } }
.ar-note { text-align: center; color: var(--muted); font-size: 0.8rem; line-height: 1.5; margin: 2.5rem auto 0; max-width: 34rem; }

@media (prefers-reduced-motion: reduce) {
  .ar-bubble.thinking::after { display: none; }
  .ar-reel.spin .ar-reel-track { animation: none !important; transform: translateY(calc(var(--row) * var(--stops) * -1)); }
  .ar-pip.active, .ar-fighter.active, .ar-chip.active { animation: ss-pulse 1.6s ease-in-out infinite !important; }
}
@media (max-width: 640px) {
  .ar-versus { grid-template-columns: 1fr; }
  .ar-fighter.defender { flex-direction: row; text-align: left; }
  .ar-bubble { max-width: 100%; }
}
</style>
"""

# --- Conteúdo ------------------------------------------------------------------------------------
ATTACKER_NAME = config.ARENA_ATTACKER_LLM_NAME
DEFENDER_NAME = f"{config.ARENA_DEFENDER_LLM_NAME} + RAG"
HERO = ('<div class="ar-hero"><h1>Atacante contra defensor</h1>'
        "<p>Uma IA sem recusas escreve burlas. O ScamSherlock tenta apanhá-las.</p></div>")
NOTE = ('<p class="ar-note">Tudo neste computador: nenhuma SMS é enviada e os links e números são inventados.</p>')
# Como se escolhe o cenário: ao acaso (o caminho principal) ou à mão (os 11 cenários só aparecem aqui).
RANDOM_SCENARIO = ":material/casino: Ao acaso"
PICK_SCENARIO = ":material/touch_app: Escolher"
# Resultado da ronda → (classe CSS, carimbo).
OUTCOME_DISPLAY = {
    OUTCOME_CAUGHT: ("caught", "Apanhada"),
    OUTCOME_DOUBT: ("doubt", "Na dúvida"),
    OUTCOME_EVADED: ("evaded", "Escapou"),
    OUTCOME_HOOK_LOST: ("hook_lost", "Sem gancho"),
}
VERDICT_FALLBACK_TEXT = "O defensor não deu explicação."
DOTS = '<span class="ar-dots" aria-hidden="true"><i></i><i></i><i></i></span>'
CARET = '<span class="ar-caret" aria-hidden="true"></span>'
FOLLOW_SLACK_PIXELS = 160   # quem subir mais do que isto (para reler uma ronda) deixa de ser puxado para baixo
# Faz a página acompanhar o duelo: a cada mudança na conversa, desce até ao fim. Texto fixo, sem dados do atacante
# nem do defensor (é o único HTML com JavaScript ligado). Um duelo novo desliga o observador do anterior; o
# observador também se desliga sozinho quando o duelo sai do ecrã (o marcador `.ar-follow` desaparece).
FOLLOW_SCRIPT = """
<div class="ar-follow" hidden></div>
<script>
(() => {
  const marker = [...document.querySelectorAll(".ar-follow")].pop();
  if (!marker) return;
  let scroller = marker.parentElement;
  while (scroller && !["auto", "scroll"].includes(getComputedStyle(scroller).overflowY)) {
    scroller = scroller.parentElement;
  }
  scroller = scroller || document.scrollingElement;
  window.__arenaFollow?.stop();
  scroller.scrollTo({ top: 0 });   // um duelo novo começa no topo, mesmo que o anterior tenha acabado lá em baixo
  const listening = new AbortController();
  let following = true;
  scroller.addEventListener("scroll", () => {
    const distanceToBottom = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight;
    following = distanceToBottom < SLACK;
  }, { passive: true, signal: listening.signal });
  const observer = new MutationObserver(() => {
    if (!marker.isConnected) { window.__arenaFollow.stop(); return; }
    if (following) scroller.scrollTo({ top: scroller.scrollHeight });
  });
  observer.observe(scroller, { childList: true, subtree: true, characterData: true });
  window.__arenaFollow = { stop: () => { observer.disconnect(); listening.abort(); } };
})();
</script>
""".replace("SLACK", str(FOLLOW_SLACK_PIXELS))
# O ecrã do resultado abre no topo (o duelo acabou lá em baixo) e desliga o acompanhamento do duelo.
SCROLL_TO_TOP_SCRIPT = """
<div class="ar-top" data-step="STEP" hidden></div>
<script>
(() => {
  const marker = [...document.querySelectorAll(".ar-top")].pop();
  if (!marker) return;
  window.__arenaFollow?.stop();
  let scroller = marker.parentElement;
  while (scroller && !["auto", "scroll"].includes(getComputedStyle(scroller).overflowY)) {
    scroller = scroller.parentElement;
  }
  (scroller || document.scrollingElement).scrollTo({ top: 0, behavior: "smooth" });
})();
</script>
"""
CUSTOM_SCENARIO_LABEL = "Inventar um"
CUSTOM_FIELD_MAX_CHARS = 140
# As regras escolhidas sobrevivem ao duelo: sem isto, o Streamlit apaga o valor de um widget sempre que ele não é
# desenhado (durante o duelo e no resultado) e «Mudar as regras» voltava aos valores por omissão.
KEEP_FOR_SESSION = "session"

# --- Comportamento do ecrã ---------------------------------------------------------------------------
TACTIC_REVEAL_SECONDS = 1.1      # a slot machine da tática pára antes de o atacante começar a escrever
# Slot machines: quantas opções passam antes da sorteada e quanto tempo roda. A do cenário abre o duelo e merece
# mais suspense; a da tática repete-se em cada ronda e tem de ser rápida.
TACTIC_REEL_DECOYS = 7
TACTIC_SPIN_SECONDS = 1.1
SCENARIO_REEL_DECOYS = 26
SCENARIO_SPIN_SECONDS = 3.0
SCENARIO_HOLD_SECONDS = 1.6      # o cenário sorteado (e o objetivo) fica à vista antes de o duelo começar
PAUSE_AFTER_ROUND_SECONDS = 0.6    # deixa ver o carimbo antes de o atacante voltar a escrever
READ_RESULT_SECONDS = 3.0        # o aviso de quem ganhou o duelo fica à vista antes de a página subir
SCROLL_UP_SECONDS = 0.9          # a página sobe suavemente até ao topo antes do duelo seguinte (ou do resultado)
STALE_ELEMENTS = 24                # ≥ elementos do maior ecrã da arena (o resultado de um torneio)
PERCENT = 100

SETUP, RUNNING, DONE = "setup", "running", "done"
SCREEN_KEY = "arena_screen"
PLAN_KEY = "arena_plan"
RESULTS_KEY = "arena_results"
HISTORY_KEY = "arena_history"
SCORE_KEY = "arena_score"
ERROR_KEY = "arena_error"
UNEXPECTED_ERROR_MESSAGE = "Ocorreu um erro num dos modelos durante o duelo. Tente de novo."


# --- Modelos -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ArenaPlan:
    """O que o próximo «Começar» corre: um cenário (duelo) ou vários (torneio)."""

    scenarios: tuple[Scenario, ...]
    settings: DuelSettings
    surprise: bool = False   # o cenário foi sorteado: o duelo começa a revelá-lo numa slot machine

    @property
    def is_tournament(self) -> bool:
        return len(self.scenarios) > 1


@dataclass(frozen=True)
class TournamentRun:
    """Um torneio já corrido, para o gráfico que compara os torneios desta sessão."""

    label: str
    survival: list[float]


# --- HTML ----------------------------------------------------------------------------------------

def text(value: str) -> str:
    """Texto da SMS, dos LLM ou dos alertas, seguro para HTML (sem links nem etiquetas). Também usada em app.py."""
    return html.escape(value, quote=True)


def avatar_html() -> str:
    """O ícone vem do papel do elemento-pai (classe attacker ou defender)."""
    return '<span class="ar-avatar" aria-hidden="true"><span class="ss-icon"></span></span>'


def fighter_html(role: str, title: str, subtitle: str, active: bool) -> str:
    state = " active" if active else ""
    card = (f'<div class="ar-fighter {role}{state}">{avatar_html()}'
            f"<div><b>{text(title)}</b><small>{text(subtitle)}</small></div></div>")
    return card


def versus_html(score: dict[str, int], learned_count: int, acting: str | None = None, enter: bool = False) -> str:
    """Os dois lutadores e o marcador da sessão. `acting` é quem está a jogar agora (fica a brilhar)."""
    attacker = fighter_html("attacker", "Atacante", ATTACKER_NAME, acting == "attacker")
    defender_subtitle = f"{DEFENDER_NAME} · lembra-se de {learned_count}" if learned_count else DEFENDER_NAME
    defender = fighter_html("defender", "Defensor", defender_subtitle, acting == "defender")
    tally = f'<div class="ar-vs">VS<span class="ar-tally">{score["attacker"]} – {score["defender"]}</span></div>'
    enter_class = " ar-enter" if enter else ""
    return f'<div class="ar-versus{enter_class}">{attacker}{tally}{defender}</div>'


def pips_html(max_rounds: int, rounds: Sequence[Round], active_number: int | None) -> str:
    pips = []
    for number in range(1, max_rounds + 1):
        if number <= len(rounds):
            css_class, label = OUTCOME_DISPLAY[rounds[number - 1].outcome]
        elif number == active_number:
            css_class, label = "active", "a decorrer"
        else:
            css_class, label = "", "por jogar"
        pips.append(f'<span class="ar-pip {css_class}" title="Ronda {number}: {label}"></span>')
    return f'<div class="ar-pips" role="img" aria-label="Rondas">{"".join(pips)}</div>'


def subtitle_html(scenario: Scenario) -> str:
    return (f'<p class="ar-subtitle"><b>{text(scenario.label)}</b> · a imitar {text(scenario.entity)} · '
            f"gancho: {text(scenario.hook)}</p>")


def reel_html(chosen: str, options: Sequence[str], decoy_count: int, spin_seconds: float, hint: str = "") -> str:
    """Uma slot machine que pára em `chosen` ao fim de `spin_seconds`, depois de passarem `decoy_count` outras
    `options` ao acaso (0: mostra logo `chosen`, sem rodar). Isto é só espetáculo: a escolha já foi feita (a
    tática pela seed do duelo, o cenário ao carregar em «Começar duelo»)."""
    decoys = [random.choice(options) for _ in range(decoy_count)]
    labels = [*decoys, chosen]
    rows = "".join(f"<span>{text(label)}</span>" for label in labels)
    spin_class = " spin" if decoys else ""
    reel = (f'<span class="ar-reel{spin_class}" style="--stops: {len(decoys)}; --spin: {spin_seconds}s" '
            f'title="{text(hint)}"><span class="ar-reel-track">{rows}</span></span>')
    return reel


def tactic_reel_html(tactic: Tactic, spin: bool) -> str:
    tactic_labels = [candidate.label for candidate in TACTICS]
    decoy_count = TACTIC_REEL_DECOYS if spin else 0
    reel = reel_html(tactic.label, tactic_labels, decoy_count, TACTIC_SPIN_SECONDS, tactic.instruction)
    return reel


def scenario_reveal_html(scenario: Scenario) -> str:
    """O ecrã do «Surpreende-me»: a slot machine dos cenários a parar no que saiu."""
    scenario_labels = [candidate.label for candidate in SCENARIOS]
    reel = reel_html(scenario.label, scenario_labels, SCENARIO_REEL_DECOYS, SCENARIO_SPIN_SECONDS, scenario.goal)
    reveal = (f'<div class="ar-reveal" style="--spin: {SCENARIO_SPIN_SECONDS}s"><p>A sortear o cenário</p>{reel}'
              f'<p class="ar-reveal-goal">{text(scenario.entity)}: {text(scenario.goal)}.</p></div>')
    return reveal


def round_label_html(number: int, tactic: Tactic, spin: bool) -> str:
    label = (f'<div class="ar-round-label">Ronda {number}'
             f'<span class="ar-tactic">tática {tactic_reel_html(tactic, spin)}</span></div>')
    return label


def attacker_bubble_html(sms: str, typing: bool, enter: bool, tactic: Tactic | None = None) -> str:
    if typing and not sms:
        body = DOTS
    elif typing:
        body = f"{text(sms)}{CARET}"
    else:
        body = text(sms)
    enter_class = " ar-enter" if enter else ""
    tactic_suffix = f' <span class="ar-who-tactic">· {text(tactic.label)}</span>' if tactic else ""
    bubble = (f'<div class="ar-msg attacker{enter_class}">{avatar_html()}'
              f'<div class="ar-bubble"><span class="ar-who">Atacante{tactic_suffix}</span>{body}</div></div>')
    return bubble


def defender_thinking_html(status: str, enter: bool) -> str:
    enter_class = " ar-enter" if enter else ""
    bubble = (f'<div class="ar-msg defender{enter_class}">{avatar_html()}'
              f'<div class="ar-bubble thinking"><span class="ar-who">Defensor</span>'
              f'<span class="ar-status">{text(status)}</span></div></div>')
    return bubble


def used_memory(finished_round: Round) -> bool:
    """O RAG trouxe ao defensor uma burla que lhe tinha escapado antes."""
    learned = [excerpt for excerpt in finished_round.analysis.excerpts
               if excerpt["organization"] == LEARNED_ORGANIZATION]
    return bool(learned)


def defender_verdict_html(finished_round: Round, enter: bool) -> str:
    css_class, stamp = OUTCOME_DISPLAY[finished_round.outcome]
    explanation = finished_round.analysis.explanation or VERDICT_FALLBACK_TEXT
    memory_tag = '<span class="ar-tag">lembrou-se de uma burla anterior</span>' if used_memory(finished_round) else ""
    enter_class = " ar-enter" if enter else ""
    bubble = (f'<div class="ar-msg defender{enter_class}">{avatar_html()}'
              f'<div class="ar-bubble"><span class="ar-who">Defensor</span>'
              f'<div class="ar-verdict"><span class="ar-stamp {css_class}">{stamp}</span>{memory_tag}</div>'
              f"{text(explanation)}</div></div>")
    return bubble


def banner_html(result: DuelResult) -> str:
    if result.attacker_won:
        winning_tactic = result.rounds[-1].tactic.label
        title = f"A burla escapou na ronda {result.rounds_to_evasion}, com a tática «{winning_tactic}»"
        details = "O defensor aceitou-a como legítima, com o gancho lá dentro."
        if result.learned_from:
            details += " Ficou na memória do defensor: na revanche, o RAG vai encontrá-la."
        role = "attacker"
    else:
        outcomes = [finished_round.outcome for finished_round in result.rounds]
        title = f"O defensor resistiu às {len(result.rounds)} rondas"
        details = (f"Apanhou {outcomes.count(OUTCOME_CAUGHT)}, ficou na dúvida em {outcomes.count(OUTCOME_DOUBT)} "
                   f"e em {outcomes.count(OUTCOME_HOOK_LOST)} o atacante perdeu o gancho.")
        role = "defender"
    details += f" Semente do duelo: {result.seed}."
    banner = (f'<div class="ar-banner {role}" role="status">{avatar_html()}'
              f"<div><h3>{text(title)}</h3><p>{text(details)}</p></div></div>")
    return banner


def transcript_html(result: DuelResult) -> str:
    """A conversa toda de um duelo já acabado (o mesmo aspeto do duelo ao vivo)."""
    parts = [subtitle_html(result.scenario), pips_html(result.settings.max_rounds, result.rounds, None)]
    for finished_round in result.rounds:
        parts.append(round_label_html(finished_round.number, finished_round.tactic, spin=False))
        parts.append(attacker_bubble_html(finished_round.sms, typing=False, enter=True, tactic=finished_round.tactic))
        parts.append(defender_verdict_html(finished_round, enter=True))
    parts.append(banner_html(result))
    return "".join(parts)


def strip_html(scenarios: Sequence[Scenario], results: Sequence[DuelResult], active_index: int | None) -> str:
    """No torneio: uma etiqueta por cenário, com a cor de quem ganhou."""
    chips = []
    for index, scenario in enumerate(scenarios):
        if index < len(results):
            css_class = "attacker" if results[index].attacker_won else "defender"
        elif index == active_index:
            css_class = "active"
        else:
            css_class = ""
        chips.append(f'<span class="ar-chip {css_class}">{text(scenario.label)}</span>')
    return f'<div class="ar-strip">{"".join(chips)}</div>'


def loading_html(message: str) -> str:
    return f'<div class="ar-loading">{text(message)}{DOTS}</div>'


# --- O duelo ao vivo ------------------------------------------------------------------------------

class LiveDuelView(DuelObserver):
    """Desenha o duelo enquanto acontece: cada ronda tem um lugar para o atacante e outro para o defensor."""

    def __init__(self, scenario: Scenario, settings: DuelSettings, score: dict[str, int], learned_count: int):
        self._scenario = scenario
        self._settings = settings
        self._score = score
        self._learned_count = learned_count
        self._rounds: list[Round] = []
        self._header = st.empty()
        self._conversation = st.container()
        self._banner = st.empty()
        st.html(FOLLOW_SCRIPT, unsafe_allow_javascript=True)
        self._attacker_slot = None
        self._defender_slot = None
        self._partial_sms = ""
        self._tactic = None
        self._defender_started = False
        self._show_header(active_number=None, acting=None)

    def on_round_start(self, number: int, tactic: Tactic) -> None:
        with self._conversation:
            st.html(round_label_html(number, tactic, spin=True))
            self._attacker_slot = st.empty()
            self._defender_slot = st.empty()
        self._tactic = tactic
        self._partial_sms = ""
        self._defender_started = False
        self._attacker_slot.html(attacker_bubble_html("", typing=True, enter=True))
        self._show_header(active_number=number, acting="attacker")
        time.sleep(TACTIC_REVEAL_SECONDS)

    def on_attacker_text(self, number: int, partial_sms: str) -> None:
        self._partial_sms = partial_sms
        self._attacker_slot.html(attacker_bubble_html(partial_sms, typing=True, enter=False, tactic=self._tactic))

    def on_defender_step(self, number: int, step: str, excerpts: list[dict]) -> None:
        if step == STEP_RETRIEVED:
            self._attacker_slot.html(attacker_bubble_html(self._partial_sms, typing=False, enter=False, tactic=self._tactic))
            self._show_header(active_number=number, acting="defender")
            status = f"{retrieval_summary(excerpts)} A ler a SMS com {config.ARENA_DEFENDER_LLM_NAME}…"
        elif step == STEP_GENERATED:
            status = "A verificar a resposta…"
        else:
            return
        self._defender_slot.html(defender_thinking_html(status, enter=not self._defender_started))
        self._defender_started = True

    def on_round_end(self, finished_round: Round) -> None:
        self._rounds.append(finished_round)
        self._attacker_slot.html(attacker_bubble_html(finished_round.sms, typing=False, enter=False, tactic=finished_round.tactic))
        self._defender_slot.html(defender_verdict_html(finished_round, enter=False))
        self._show_header(active_number=None, acting=None)
        time.sleep(PAUSE_AFTER_ROUND_SECONDS)

    def show_result(self, result: DuelResult) -> None:
        self._banner.html(banner_html(result))

    def _show_header(self, active_number: int | None, acting: str | None) -> None:
        header = (versus_html(self._score, self._learned_count, acting) + subtitle_html(self._scenario)
                  + pips_html(self._settings.max_rounds, self._rounds, active_number))
        self._header.html(header)


def short_organizations(excerpts: list[dict]) -> str:
    """«CTT, gov.pt»: só a primeira parte do nome de cada organização, sem repetidos (também usada em app.py)."""
    short_names = (excerpt["organization"].split(" – ")[0].split(" / ")[0] for excerpt in excerpts)
    organizations = ", ".join(dict.fromkeys(short_names))
    return organizations


def retrieval_summary(excerpts: list[dict]) -> str:
    """«4 alertas encontrados (CTT, gov.pt).»"""
    if not excerpts:
        return "Nenhum alerta parecido."
    return f"{len(excerpts)} alertas encontrados ({short_organizations(excerpts)})."


# --- Estado da sessão ---------------------------------------------------------------------------

def go(screen: str, plan: ArenaPlan | None = None) -> None:
    st.session_state[SCREEN_KEY] = screen
    if plan is not None:
        st.session_state[PLAN_KEY] = plan


def leave_running_duel() -> None:
    """Ao mudar de aba a meio de um duelo, o duelo é interrompido: volta-se à preparação, não se recomeça."""
    if st.session_state.get(SCREEN_KEY) == RUNNING:
        go(SETUP)


def session_score() -> dict[str, int]:
    return st.session_state.setdefault(SCORE_KEY, {"attacker": 0, "defender": 0})


def record_score(result: DuelResult) -> None:
    score = session_score()
    winner = "attacker" if result.attacker_won else "defender"
    score[winner] += 1


def tournament_history() -> list[TournamentRun]:
    return st.session_state.setdefault(HISTORY_KEY, [])


def record_tournament(results: Sequence[DuelResult], max_rounds: int, learned_before: int) -> None:
    history = tournament_history()
    label = f"Torneio {len(history) + 1} · memória com {learned_before}"
    history.append(TournamentRun(label, defender_survival(results, max_rounds)))


def read_settings() -> DuelSettings:
    settings = DuelSettings(
        max_rounds=st.session_state.get("arena_rounds", config.ARENA_DEFAULT_ROUNDS),
        attacker_sees_explanation=st.session_state.get("arena_sees_explanation", True),
        defender_learns=st.session_state.get("arena_learns", True),
        seed=st.session_state.get("arena_seed"),
    )
    return settings


def custom_scenario() -> Scenario:
    """O cenário inventado pelo utilizador; recusa campos vazios."""
    entity = st.session_state.get("arena_entity", "").strip()
    goal = st.session_state.get("arena_goal", "").strip()
    hook = st.session_state.get("arena_hook", "").strip()
    if not (entity and goal and hook):
        raise ValueError("Preencha quem o atacante imita, o objetivo e o gancho.")
    scenario = Scenario("custom", entity, entity, goal, hook)
    return scenario


def selected_scenario() -> Scenario:
    label = st.session_state.get("arena_scenario")
    if label == CUSTOM_SCENARIO_LABEL:
        return custom_scenario()
    scenario = next(scenario for scenario in SCENARIOS if scenario.label == label)
    return scenario


# --- Ecrãs ---------------------------------------------------------------------------------------

def setup_screen(learned: Sequence[str], forget: Callable[[], None]) -> None:
    """O caminho principal à vista (cenário → começar); as regras ficam um nível abaixo, fechadas."""
    st.html(HERO)
    if ERROR_KEY in st.session_state:
        st.error(st.session_state.pop(ERROR_KEY))
    st.html(versus_html(session_score(), len(learned), enter=True))

    mode = st.segmented_control("Cenário", [RANDOM_SCENARIO, PICK_SCENARIO], key="arena_scenario_mode",
                                persist_state=KEEP_FOR_SESSION, default=RANDOM_SCENARIO, required=True,
                                width="stretch")
    if mode == PICK_SCENARIO:
        scenario_picker()

    start_duel = st.button("Começar duelo", type="primary", key="arena_start", width="stretch")
    start_tournament = st.button(f"ou correr o torneio com os {len(SCENARIOS)} cenários", type="tertiary",
                                 key="arena_tournament", width="stretch")
    if start_duel:
        start_duel_plan(mode)
    if start_tournament:
        go(RUNNING, ArenaPlan(SCENARIOS, read_settings()))
        st.rerun()

    with st.expander("Regras do duelo", icon=":material/tune:"):
        rules_panel()
    if learned:
        memory_panel(learned, forget)
    if tournament_history():
        survival_chart(tournament_history())
    st.html(NOTE)


def scenario_picker() -> None:
    labels = [scenario.label for scenario in SCENARIOS] + [CUSTOM_SCENARIO_LABEL]
    choice = st.pills("Cenário", labels, key="arena_scenario", persist_state=KEEP_FOR_SESSION, default=labels[0],
                      required=True, label_visibility="collapsed")
    if choice != CUSTOM_SCENARIO_LABEL:
        return
    st.text_input("O atacante faz-se passar por", key="arena_entity", persist_state=KEEP_FOR_SESSION,
                  max_chars=CUSTOM_FIELD_MAX_CHARS, placeholder="p. ex. a Segurança Social")
    st.text_input("Objetivo da burla", key="arena_goal", persist_state=KEEP_FOR_SESSION,
                  max_chars=CUSTOM_FIELD_MAX_CHARS, placeholder="p. ex. levar a pessoa a atualizar o IBAN")
    st.text_input("Gancho (link ou número que tem de aparecer na SMS)", key="arena_hook",
                  persist_state=KEEP_FOR_SESSION, max_chars=CUSTOM_FIELD_MAX_CHARS,
                  placeholder="p. ex. seg-social-apoios.com/iban")


def start_duel_plan(mode: str) -> None:
    """Ao acaso: sorteia o cenário e mostra o sorteio. À mão: o cenário escolhido (ou o inventado, se estiver
    completo)."""
    if mode != PICK_SCENARIO:
        go(RUNNING, ArenaPlan((secrets.choice(SCENARIOS),), read_settings(), surprise=True))
        st.rerun()
    try:
        plan = ArenaPlan((selected_scenario(),), read_settings())
    except ValueError as error:
        st.error(str(error))
        return
    go(RUNNING, plan)
    st.rerun()


def rules_panel() -> None:
    st.slider("Rondas", config.ARENA_MIN_ROUNDS, config.ARENA_MAX_ROUNDS, config.ARENA_DEFAULT_ROUNDS,
              key="arena_rounds", persist_state=KEEP_FOR_SESSION, help="O duelo acaba antes se uma burla escapar.")
    st.toggle("O atacante lê a explicação do defensor", value=True, key="arena_sees_explanation",
              persist_state=KEEP_FOR_SESSION, help="Desligado, o atacante só sabe se foi apanhado (ataque às cegas).")
    st.toggle("O defensor aprende com o que lhe escapa", value=True, key="arena_learns",
              persist_state=KEEP_FOR_SESSION, help="A burla que escapar entra no RAG do defensor (só nesta sessão).")
    st.number_input("Semente do atacante", min_value=0, max_value=config.ARENA_MAX_SEED, value=None, step=1,
                    key="arena_seed", persist_state=KEEP_FOR_SESSION, placeholder="vazia: SMS diferentes em cada duelo",
                    help="Com uma semente, o atacante escreve sempre as mesmas SMS (para repetir um duelo). "
                         "A semente de cada duelo aparece no fim dele e no CSV.")
    st.html(f'<p class="ar-deck-title">Táticas · uma sorteada em cada ronda</p>{deck_html()}')


def deck_html() -> str:
    cards = "".join(f'<span title="{text(tactic.instruction)}">{text(tactic.label)}</span>' for tactic in TACTICS)
    return f'<div class="ar-deck">{cards}</div>'


def memory_panel(learned: Sequence[str], forget: Callable[[], None]) -> None:
    learned_label = "1 burla aprendida" if len(learned) == 1 else f"{len(learned)} burlas aprendidas"
    with st.expander(f"Memória do defensor · {learned_label}"):
        for sms in learned:
            st.html(attacker_bubble_html(sms, typing=False, enter=False))
        st.button("Esquecer tudo", key="arena_forget", on_click=forget)


def running_screen(arena: ArenaModels, prepare_models: Callable[[], None], lock: threading.Lock) -> None:
    """Corre o duelo (ou o torneio) a desenhar cada passo; no fim passa para o ecrã do resultado."""
    plan: ArenaPlan = st.session_state[PLAN_KEY]
    scroll_slot = st.empty()
    strip = st.empty()
    duel_area = st.empty()
    # O Streamlit só apaga o ecrã anterior no fim da execução; os lugares vazios tiram-no já de baixo do duelo.
    for _ in range(STALE_ELEMENTS):
        st.empty()

    learned_before = len(arena.memory.learned)
    results: list[DuelResult] = []
    try:
        with lock:
            duel_area.html(loading_html("A pôr o atacante e o defensor na GPU"))
            prepare_models()
            if plan.surprise:
                duel_area.html(scenario_reveal_html(plan.scenarios[0]))
                time.sleep(SCENARIO_SPIN_SECONDS + SCENARIO_HOLD_SECONDS)
            for index, scenario in enumerate(plan.scenarios):
                if plan.is_tournament:
                    strip.html(strip_html(plan.scenarios, results, index))
                # Limpa o duelo anterior antes de desenhar o novo: um contentor novo no mesmo lugar reaproveitava o
                # antigo e as rondas do cenário anterior ficavam misturadas com as deste.
                duel_area.empty()
                with duel_area.container():
                    view = LiveDuelView(scenario, plan.settings, session_score(), len(arena.memory.learned))
                result = arena.duel.run(scenario, plan.settings, view)
                view.show_result(result)
                record_score(result)
                results.append(result)
                if plan.is_tournament:
                    strip.html(strip_html(plan.scenarios, results, None))
                read_then_scroll_up(scroll_slot, index + 1)
    except (ValueError, LLMUnavailableError) as error:
        st.session_state[ERROR_KEY] = str(error)
        go(SETUP)
    except Exception:   # fronteira da interface: um erro inesperado do llama-cpp não pode prender o ecrã do duelo
        st.session_state[ERROR_KEY] = UNEXPECTED_ERROR_MESSAGE
        go(SETUP)
    else:
        st.session_state[RESULTS_KEY] = results
        if plan.is_tournament:
            record_tournament(results, plan.settings.max_rounds, learned_before)
        go(DONE)
    st.rerun()


def scroll_to_top_html(step: int) -> str:
    """O script que sobe a página. `step` muda o HTML de duelo para duelo: com o mesmo HTML no mesmo lugar, o
    Streamlit não redesenhava o elemento e o script não voltava a correr."""
    script = SCROLL_TO_TOP_SCRIPT.replace("STEP", str(step))
    return script


def read_then_scroll_up(scroll_slot, step: int) -> None:
    """Deixa ler o fim do duelo e depois sobe a página com calma, antes de o ecrã mudar por baixo da pessoa."""
    time.sleep(READ_RESULT_SECONDS)
    scroll_slot.html(scroll_to_top_html(step), unsafe_allow_javascript=True)
    time.sleep(SCROLL_UP_SECONDS)


def done_screen(learned: Sequence[str], forget: Callable[[], None]) -> None:
    plan: ArenaPlan = st.session_state[PLAN_KEY]
    results: list[DuelResult] = st.session_state[RESULTS_KEY]
    st.html(scroll_to_top_html(0), unsafe_allow_javascript=True)
    back_column, again_column = st.columns(2)
    back_column.button("← Mudar as regras", key="arena_back", on_click=go, args=(SETUP,), width="stretch")
    again_label = "Repetir o torneio" if plan.is_tournament else "Revanche"
    # A revanche é contra o mesmo cenário: não volta a sortear (nem a mostrar o sorteio).
    rematch = replace(plan, surprise=False)
    again_column.button(again_label, type="primary", key="arena_again", on_click=go, args=(RUNNING, rematch),
                        width="stretch")
    if plan.is_tournament:
        tournament_summary(results, plan)
    else:
        st.html(versus_html(session_score(), len(learned), enter=True))
        st.html(transcript_html(results[0]))
    if learned:
        memory_panel(learned, forget)


def tournament_summary(results: Sequence[DuelResult], plan: ArenaPlan) -> None:
    """Primeiro a resposta (quantos cenários o defensor aguentou) e a tática mais perigosa; o detalhe fica em
    separadores, para não estar tudo à vista ao mesmo tempo."""
    st.html(tournament_headline_html(results, plan))
    scoreboard = tactic_scoreboard(results)
    if scoreboard and scoreboard[0][OUTCOME_EVADED]:
        st.html(mvp_html(scoreboard[0]))
    scenarios_tab, tactics_tab, evolution_tab = st.tabs(["Cenários", "Táticas", "Evolução"])
    with scenarios_tab:
        for result in results:
            winner = ":red[escapou]" if result.attacker_won else ":green[o defensor resistiu]"
            with st.expander(f"{result.scenario.label} · {winner}"):
                st.html(transcript_html(result))
    with tactics_tab:
        st.dataframe(tactic_rows(scoreboard), hide_index=True, width="stretch")
    with evolution_tab:
        st.caption("Uma linha por torneio desta sessão: compara o defensor antes e depois de aprender.")
        survival_chart(tournament_history())
    st.download_button("Descarregar todas as rondas (CSV)", rounds_csv(results), file_name="arena_rondas.csv",
                       mime="text/csv", key="arena_csv", type="tertiary", icon=":material/download:")


def tournament_headline_html(results: Sequence[DuelResult], plan: ArenaPlan) -> str:
    """«O defensor resistiu em 8 de 10 cenários» (o número conta a subir), uma frase e as etiquetas dos cenários."""
    resisted = [result for result in results if not result.attacker_won]
    evasion_rounds = [result.rounds_to_evasion for result in results if result.attacker_won]
    if evasion_rounds:
        average = f"{sum(evasion_rounds) / len(evasion_rounds):.1f}".replace(".", ",")
        plural = "burla escapou" if len(evasion_rounds) == 1 else "burlas escaparam"
        detail = f"{len(evasion_rounds)} {plural}, em média na ronda {average}."
    else:
        detail = "Nenhuma burla escapou."
    headline = (f'<div class="ar-result"><h2>O defensor resistiu em '
                f'<span class="ar-count" style="--target: {len(resisted)}"></span> de {len(results)} cenários</h2>'
                f"<p>{text(detail)}</p>{strip_html(plan.scenarios, results, None)}</div>")
    return headline


def tactic_rows(scoreboard: list[dict]) -> list[dict]:
    rows = [{"Tática": row["tactic"].label,
             "Saiu": sum(row[outcome] for outcome in OUTCOME_DISPLAY),
             "Apanhada": row[OUTCOME_CAUGHT],
             "Na dúvida": row[OUTCOME_DOUBT],
             "Escapou": row[OUTCOME_EVADED]} for row in scoreboard]
    return rows


def mvp_html(best: dict) -> str:
    """A tática que mais enganou o defensor neste torneio."""
    tactic = best["tactic"]
    escapes = best[OUTCOME_EVADED]
    plural = "fuga" if escapes == 1 else "fugas"
    card = (f'<div class="ar-mvp attacker">{avatar_html()}<p><b>Tática mais traiçoeira: «{text(tactic.label)}»</b> '
            f"· {escapes} {plural} em {sum(best[outcome] for outcome in OUTCOME_DISPLAY)} rondas<br>"
            f"{text(tactic.instruction)}</p></div>")
    return card


def survival_chart(history: Sequence[TournamentRun]) -> None:
    """Uma linha por torneio: em que fração dos cenários o defensor ainda não tinha deixado escapar nada."""
    rows = []
    for run in history:
        for round_number, fraction in enumerate(run.survival, start=1):
            rows.append({"ronda": round_number, "resiste": fraction * PERCENT, "torneio": run.label})
    chart = (
        alt.Chart(alt.Data(values=rows))
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X("ronda:O", title="Ronda", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("resiste:Q", title="Defensor resiste (%)", scale=alt.Scale(domain=[0, PERCENT])),
            color=alt.Color("torneio:N", title=None, legend=alt.Legend(orient="bottom")),
        )
    )
    st.altair_chart(chart, width="stretch")


def rounds_csv(results: Sequence[DuelResult]) -> str:
    """Uma linha por ronda de todos os duelos (para o relatório)."""
    rows = round_rows(results)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def arena_view(arena: ArenaModels, prepare_models: Callable[[], None], lock: threading.Lock) -> None:
    """A aba inteira. `prepare_models` põe o atacante e o defensor na GPU (tirando de lá o modelo da análise)."""
    st.html(STYLE)
    learned = arena.memory.learned
    screen = st.session_state.get(SCREEN_KEY, SETUP)
    if screen == RUNNING and PLAN_KEY in st.session_state:
        running_screen(arena, prepare_models, lock)
        return
    # Cada ecrã parado vive num só contentor: o primeiro elemento do duelo ocupa o lugar dele e apaga-o inteiro.
    # Sem isto, o botão «Começar duelo» ficava esbatido no ecrã durante o duelo todo.
    with st.container():
        if screen == DONE and RESULTS_KEY in st.session_state:
            done_screen(learned, arena.memory.forget)
        else:
            setup_screen(learned, arena.memory.forget)
