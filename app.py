"""Interface do ScamSherlock. Três abas: «Analisar SMS», «Arena» (atacante contra defensor, em app_arena.py) e
«Albertina» (a vítima fingida que faz perder tempo ao burlão, em app_bait.py).

A análise tem três ecrãs, um de cada vez:

1. entrada  — uma caixa grande no meio da página para colar a SMS;
2. análise  — a SMS como «prova», com os passos reais a acontecer (pesquisa, modelo, verificação);
3. resultado — o relatório do caso (veredicto, porquê, o que fazer, fontes) e o botão para voltar.

Tudo local: o Streamlit só serve a página em localhost (ver `.streamlit/config.toml`).
Texto vindo da SMS, do LLM ou dos alertas passa sempre por `html.escape`: um link fraudulento nunca fica clicável.

Uso (dentro da pasta ScamSherlock):
    streamlit run app.py
"""

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import streamlit as st

import config
from core.analysis import STEP_GENERATED, STEP_RETRIEVED, Analysis, SmsAnalyser, validate_sms
from app_arena import ArenaModels, arena_view, build_arena, leave_running_duel, short_organizations, text
from app_bait import bait_view, leave_running_conversation, start_from_sms
from core.bait import BaitConversation, build_scammer_generator, build_victim_generator
from core.llm_local import GpuModelSwitcher, LLMUnavailableError, TakingTurnsGenerator

# --- Sistema de design ---------------------------------------------------------------------------
# Ícones desenhados (24×24, traço 2). O Streamlit remove <svg> do HTML, por isso entram como máscara
# CSS (`mask-image`) pintada com `currentColor`.
ICONS = {
    "lens": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="m15.5 15.5 5 5"/>',
    "fraud": '<path d="M12 4.5 3.5 19h17L12 4.5Z"/><path d="M12 10v3.6"/><path d="M12 16.4h.01"/>',
    "legit": '<path d="m6.5 12.4 3.6 3.6 7.4-7.6"/>',
    "unsure": '<path d="M9.4 9.2a2.7 2.7 0 1 1 3.8 2.5c-.7.3-1.2.9-1.2 1.6v.5"/><path d="M12 17h.01"/>',
    "check": '<path d="m6.5 12.4 3.6 3.6 7.4-7.6"/>',
    "chevron": '<path d="m6 9 6 6 6-6"/>',
    "external": '<path d="M14 4h6v6"/><path d="M20 4 11 13"/><path d="M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/>',
    "sword": '<path d="M14.5 17.5 3 6V3h3l11.5 11.5"/><path d="m13 19 6-6"/><path d="m16 16 4 4"/><path d="m19 21 2-2"/>',
    "granny": '<g stroke-width="1.5"><circle cx="12" cy="3.9" r="2.3"/><circle cx="12" cy="14" r="7.6"/>'
              '<path d="M4.9 11.4c3.4.2 5.8-1.3 7.1-4.2 1.3 2.9 3.7 4.4 7.1 4.2"/><circle cx="9.1" cy="14.6" r="2"/>'
              '<circle cx="14.9" cy="14.6" r="2"/><path d="M11.1 14.4c.5-.4 1.3-.4 1.8 0"/>'
              '<path d="M10 18.6c1.2.8 2.8.8 4 0"/></g>',
    "lock": '<rect x="5.5" y="11" width="13" height="9" rx="2"/><path d="M8.5 11V8a3.5 3.5 0 0 1 7 0v3"/>',
    "unlock": '<rect x="5.5" y="11" width="13" height="9" rx="2"/><path d="M8.5 11V7.5a3.5 3.5 0 0 1 6.7-1.4"/>',
    "shield": '<path d="M12 3 5 6v5c0 4.5 3 8.3 7 10 4-1.7 7-5.5 7-10V6l-7-3Z"/><path d="m9 12 2 2 4-4"/>',
}


def icon_url(name: str) -> str:
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
           f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')
    return f'url("data:image/svg+xml,{quote(svg)}")'


ICON_VARIABLES = "\n".join(f"  --icon-{name}: {icon_url(name)};" for name in ICONS)

STYLE = """
<style>
:root {
  --canvas: #0B1220; --surface: #111B2D; --well: #0D1626;
  --ink: #E7ECF4; --ink-soft: #AEBACB; --muted: #7D8BA0; --line: #1F2C44; --line-soft: #18233A;
  --primary: #2563C9; --primary-strong: #2C70DD; --link: #8DB6EC; --focus: #5B93E0;
  /* veredictos: cores escuras e saturadas, só no ícone; o fundo leva um tom muito leve */
  --fraud: #B3261E;  --fraud-tint: rgba(179, 38, 30, 0.10);
  --legit: #1F7A4D;  --legit-tint: rgba(31, 122, 77, 0.10);
  --unsure: #A15C07; --unsure-tint: rgba(161, 92, 7, 0.10);
  --radius: 1.1rem; --ease: cubic-bezier(0.16, 1, 0.3, 1);
  --shadow: 0 24px 60px -30px rgba(0, 0, 0, 0.7);
ICON_VARIABLES
}
[data-testid="stHeader"], [data-testid="stDecoration"], [data-testid="stToolbar"] { display: none !important; }
[data-testid="stApp"], .stApp {
  background: radial-gradient(56rem 32rem at 50% -8rem, rgba(37, 99, 201, 0.16), transparent 70%), var(--canvas);
}
[data-testid="stMainBlockContainer"] { max-width: 44rem; padding: 2rem 1.5rem 3rem; }
::selection { background: var(--primary); color: #fff; }
textarea { caret-color: var(--focus); }
.ss-icon { flex: none; display: inline-block; width: 1.25rem; height: 1.25rem; background: currentColor;
           -webkit-mask: var(--glyph) center / contain no-repeat; mask: var(--glyph) center / contain no-repeat; }
@keyframes ss-rise { from { opacity: 0; transform: translateY(0.75rem); } to { opacity: 1; transform: none; } }
@keyframes ss-pop { from { transform: scale(0.5); opacity: 0; } to { transform: none; opacity: 1; } }

.ss-brand { display: flex; align-items: center; gap: 0.5rem; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
.ss-brand .ss-icon { --glyph: var(--icon-lens); color: var(--link); }

/* 1. entrada: tudo ao centro */
.ss-hero { text-align: center; margin: 13vh 0 1.75rem; animation: ss-rise 0.6s var(--ease) both; }
.ss-hero h1 { font-size: clamp(2.1rem, 5vw, 3rem); font-weight: 700; letter-spacing: -0.035em; line-height: 1.08;
              margin: 0 0 0.85rem; padding: 0; color: var(--ink); }
.ss-hero p { color: var(--ink-soft); font-size: 1.08rem; line-height: 1.55; margin: 0 auto; max-width: 30rem; }
button[data-variant="segmented_control"][data-selected="true"] * { color: #fff; }
button[data-variant="segmented_control"][data-selected="true"] { background: rgba(37, 99, 201, 0.38); }
[data-testid="stForm"] { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
                         box-shadow: var(--shadow); padding: 0.9rem; animation: ss-rise 0.6s var(--ease) 0.08s both; }
[data-testid="stTextArea"] label { display: none; }
[data-testid="stTextArea"] textarea { font-size: 1.05rem; line-height: 1.6; background: var(--well); padding: 1rem 1.1rem; }
[data-testid="stFormSubmitButton"] button { padding: 0.75rem 1rem; font-size: 1rem; font-weight: 600;
  transition: background-color 0.15s var(--ease), transform 0.15s var(--ease); }
[data-testid="stFormSubmitButton"] button:hover { background: var(--primary-strong); border-color: var(--primary-strong); }
[data-testid="stFormSubmitButton"] button:active,
[data-testid="stButton"] button:active { transform: scale(0.98); }
[data-testid="stFormSubmitButton"] button:focus-visible,
[data-testid="stButton"] button:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; box-shadow: none; }
.ss-try { text-align: center; color: var(--muted); font-size: 0.85rem; margin: 1.5rem 0 0.25rem;
          animation: ss-rise 0.6s var(--ease) 0.16s both; }
[data-testid="stButton"] button[kind="tertiary"] { color: var(--ink-soft); font-size: 0.9rem; padding: 0.2rem 0.4rem;
  transition: color 0.15s var(--ease), transform 0.1s var(--ease); }
[data-testid="stButton"] button[kind="tertiary"]:hover { color: var(--ink); text-decoration: underline;
  text-underline-offset: 0.25em; }
.ss-note { text-align: center; color: var(--muted); font-size: 0.8rem; line-height: 1.5; margin: 3.5rem auto 0; max-width: 32rem; }

/* 2. análise: a SMS como prova, com uma linha de leitura, e os passos reais por baixo */
.ss-stage { margin: 11vh 0 0; animation: ss-rise 0.5s var(--ease) both; }
.ss-stage h2 { text-align: center; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 1.5rem;
               padding: 0; color: var(--ink); }
.ss-evidence { position: relative; overflow: hidden; background: var(--surface); border: 1px solid var(--line);
               border-radius: var(--radius); padding: 1.25rem 1.4rem; color: var(--ink-soft); line-height: 1.6;
               white-space: pre-line; box-shadow: var(--shadow); }
.ss-evidence::after { content: ""; position: absolute; inset: 0 0 auto 0; height: 3.5rem; pointer-events: none;
  background: linear-gradient(180deg, transparent, rgba(91, 147, 224, 0.10) 75%, rgba(91, 147, 224, 0.45) 98%, transparent);
  animation: ss-scan 1.9s cubic-bezier(0.45, 0, 0.55, 1) infinite; }
@keyframes ss-scan { from { transform: translateY(-3.5rem); } to { transform: translateY(12rem); } }
.ss-steps { list-style: none; margin: 1.75rem auto 0 !important; padding: 0 !important; max-width: 26rem; display: grid; gap: 1rem; }
.ss-steps li { display: flex; gap: 0.85rem; align-items: flex-start; margin: 0 !important; padding: 0 !important; }
.ss-steps li::marker { content: none; }
.ss-mark { flex: none; width: 1.5rem; height: 1.5rem; border-radius: 50%; border: 1.5px solid var(--muted);
           display: grid; place-items: center; margin-top: 0.05rem; }
.ss-steps strong { display: block; font-weight: 600; color: var(--muted); line-height: 1.4; }
.ss-detail { display: block; font-size: 0.85rem; color: var(--muted); margin-top: 0.1rem; }
.ss-steps li.active strong, .ss-steps li.done strong { color: var(--ink); }
.ss-steps li.active .ss-mark { border-top-color: var(--focus); animation: ss-spin 0.8s linear infinite; }
.ss-steps li.done .ss-mark { background: var(--primary); border-color: var(--primary); animation: ss-pop 0.35s var(--ease) both; }
.ss-steps li.done .ss-mark::before { content: ""; width: 0.85rem; height: 0.85rem; background: #fff;
  -webkit-mask: var(--icon-check) center / contain no-repeat; mask: var(--icon-check) center / contain no-repeat; }
@keyframes ss-spin { to { transform: rotate(360deg); } }

/* 3. resultado: o relatório do caso */
[data-testid="stButton"] button[kind="secondary"] { background: transparent; border: 1px solid var(--line);
  color: var(--ink-soft); border-radius: 999px; padding: 0.35rem 0.95rem; min-height: 0;
  transition: border-color 0.15s var(--ease), color 0.15s var(--ease), transform 0.1s var(--ease); }
[data-testid="stButton"] button[kind="secondary"]:hover { border-color: var(--focus); color: var(--ink); }
.ss-quote { margin: 1.5rem 0 1rem; color: var(--ink-soft); font-size: 0.92rem; line-height: 1.55; white-space: pre-line;
            animation: ss-rise 0.45s var(--ease) both; }
.ss-quote b { display: block; color: var(--muted); font-weight: 700; font-size: 0.75rem; letter-spacing: 0.08em;
              text-transform: uppercase; margin-bottom: 0.3rem; }
.ss-report { background: var(--surface); border: 1px solid var(--line); border-radius: var(--radius);
             box-shadow: var(--shadow); overflow: hidden; animation: ss-rise 0.5s var(--ease) 0.05s both; }
.ss-report > section, .ss-report > footer { animation: ss-rise 0.35s var(--ease) both; }
.ss-report > :nth-child(2) { animation-delay: 0.10s; }
.ss-report > :nth-child(3) { animation-delay: 0.14s; }
.ss-report > :nth-child(4) { animation-delay: 0.18s; }
.ss-report > :nth-child(5) { animation-delay: 0.22s; }

.ss-verdict { display: flex; gap: 1rem; align-items: center; padding: 1.5rem 1.6rem; border-bottom: 1px solid var(--line); }
.ss-badge { flex: none; width: 2.6rem; height: 2.6rem; border-radius: 50%; display: grid; place-items: center;
            animation: ss-pop 0.5s var(--ease) 0.1s both; }
.ss-badge .ss-icon { color: #fff; width: 1.35rem; height: 1.35rem; }
.ss-verdict h2 { font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 0.15rem; padding: 0;
                 color: var(--ink); line-height: 1.25; }
.ss-verdict p { margin: 0; color: var(--ink-soft); line-height: 1.5; }
.ss-verdict.fraud  { background: var(--fraud-tint); }  .ss-verdict.fraud .ss-badge  { background: var(--fraud); }
.ss-verdict.legit  { background: var(--legit-tint); }  .ss-verdict.legit .ss-badge  { background: var(--legit); }
.ss-verdict.unsure { background: var(--unsure-tint); } .ss-verdict.unsure .ss-badge { background: var(--unsure); }
.ss-verdict.fraud .ss-icon  { --glyph: var(--icon-fraud); }
.ss-verdict.legit .ss-icon  { --glyph: var(--icon-legit); }
.ss-verdict.unsure .ss-icon { --glyph: var(--icon-unsure); }

.ss-block { padding: 1.25rem 1.6rem; border-bottom: 1px solid var(--line-soft); }
.ss-block h3 { font-size: 0.75rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
               color: var(--muted); margin: 0 0 0.5rem; padding: 0; }
.ss-block p { margin: 0; line-height: 1.65; color: var(--ink); white-space: pre-line; }
.ss-block.ss-action p { font-weight: 600; }
.ss-count { font-weight: 500; letter-spacing: 0; text-transform: none; margin-left: 0.35rem; }

.ss-sources { list-style: none; margin: 0 !important; padding: 0 !important; }
.ss-sources li { margin: 0 !important; padding: 0 !important; border-top: 1px solid var(--line-soft); }
.ss-sources li:first-child { border-top: 0; }
.ss-sources li::marker { content: none; }
.ss-sources summary { cursor: pointer; list-style: none; position: relative; display: grid; gap: 0.1rem;
                      padding: 0.7rem 2rem 0.7rem 0; border-radius: 0.5rem; }
.ss-sources summary::-webkit-details-marker { display: none; }
.ss-sources summary::after { content: ""; position: absolute; right: 0.2rem; top: 50%; width: 1rem; height: 1rem;
  margin-top: -0.5rem; background: var(--muted); -webkit-mask: var(--icon-chevron) center / contain no-repeat;
  mask: var(--icon-chevron) center / contain no-repeat; transition: transform 0.3s var(--ease); }
.ss-sources details[open] summary::after { transform: rotate(180deg); }
.ss-sources summary:hover .ss-title { color: var(--link); }
.ss-sources summary:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
.ss-org { font-size: 0.8rem; color: var(--muted); }
.ss-title { font-weight: 600; color: var(--ink); line-height: 1.4; transition: color 0.2s var(--ease); }
.ss-excerpt { padding: 0 2rem 0.9rem 0; animation: ss-rise 0.35s var(--ease) both; }
.ss-excerpt blockquote { margin: 0 0 0.6rem; padding: 0 0 0 0.85rem; border-left: 1px solid var(--line);
                         color: var(--ink-soft); line-height: 1.6; white-space: pre-line; }
.ss-excerpt a { display: inline-flex; align-items: center; gap: 0.35rem; color: var(--link); font-weight: 600; text-decoration: none; }
.ss-excerpt a:hover { text-decoration: underline; text-underline-offset: 0.2em; }
.ss-excerpt a .ss-icon { --glyph: var(--icon-external); width: 0.9rem; height: 0.9rem; }
.ss-empty { color: var(--muted) !important; }
.ss-foot { padding: 0.8rem 1.6rem; font-size: 0.8rem; color: var(--muted); line-height: 1.5; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .ss-evidence::after { display: none; }
  /* sem rodar nem deslizar, mas o passo em curso continua a mostrar que a análise está a correr */
  .ss-steps li.active .ss-mark { border-color: var(--focus); animation: ss-pulse 1.6s ease-in-out infinite !important; }
}
@keyframes ss-pulse { 50% { opacity: 0.35; } }
@media (max-width: 640px) {
  .ss-hero { margin-top: 8vh; } .ss-stage { margin-top: 6vh; }
  .ss-verdict, .ss-block, .ss-foot { padding-left: 1.15rem; padding-right: 1.15rem; }
}
</style>
""".replace("ICON_VARIABLES", ICON_VARIABLES)

# --- Conteúdo ------------------------------------------------------------------------------------
# Veredicto → (classe CSS, título, o que significa). Linguagem prudente: nunca «é fraude» nem «é segura».
VERDICT_DISPLAY = {
    "fraudulent": ("fraud", "Sinais compatíveis com fraude",
                   "A mensagem segue padrões descritos em alertas oficiais."),
    "legitimate": ("legit", "Sem sinais claros de fraude",
                   "Isto não garante que a mensagem é segura: o remetente não pode ser confirmado."),
    "inconclusive": ("unsure", "Inconclusivo",
                     "Os alertas disponíveis não chegam para decidir. Na dúvida, trate a mensagem com cuidado."),
}
# SMS para experimentar na demonstração (escritas à mão, não são as SMS de teste da avaliação).
EXAMPLES = {
    "Encomenda retida": "CTT: A sua encomenda está retida. Pague 1,99 EUR em https://ctt-entregas.info para reagendar a entrega.",
    "Código MB WAY": "O seu código de verificação MB WAY é 482913. Não partilhe este código com ninguém.",
    "De um familiar": "Olá, chego a casa por volta das 20h. Precisas que leve alguma coisa do supermercado?",
}
HERO = ('<div class="ss-hero"><h1>Recebeste uma SMS suspeita?</h1>'
        "<p>Cole-a abaixo. O ScamSherlock compara-a com alertas oficiais portugueses e explica, com fontes, "
        "se tem sinais de fraude.</p></div>")
NOTE = ('<p class="ss-note">Funciona sem Internet: nunca abre os links da mensagem nem verifica o remetente. '
        "Ferramenta educativa; na dúvida, contacte a entidade pelo contacto oficial que já conhece.</p>")
# Passos mostrados durante a análise: (título, texto enquanto não há resultado desse passo).
STEPS = (
    ("Pesquisar nos alertas oficiais", "Os excertos mais parecidos com a mensagem."),
    ("Ler a mensagem com o modelo local", f"{config.LLM_NAME}, neste computador."),
    ("Verificar a resposta e as fontes", "Só ficam as citações de alertas encontrados."),
)


def brand_html() -> str:
    return '<div class="ss-brand"><span class="ss-icon" aria-hidden="true"></span>ScamSherlock</div>'


def stage_html(sms_text: str, steps_done: int, details: dict[int, str]) -> str:
    """Ecrã da análise: a SMS e os passos (feitos, a decorrer, por fazer). `details` substitui o texto de um passo."""
    items = []
    for index, (title, detail) in enumerate(STEPS):
        state = "done" if index < steps_done else "active" if index == steps_done else "todo"
        items.append(f'<li class="{state}"><span class="ss-mark" aria-hidden="true"></span>'
                     f'<div><strong>{title}</strong><span class="ss-detail">{text(details.get(index, detail))}</span></div></li>')
    return (f'<div class="ss-stage" aria-busy="true"><h2>A investigar a mensagem…</h2>'
            f'<div class="ss-evidence">{text(sms_text)}</div><ol class="ss-steps">{"".join(items)}</ol></div>')


def retrieved_detail(excerpts: list[dict]) -> str:
    """«4 excertos encontrados: CTT, gov.pt.»"""
    if not excerpts:
        return "Nenhum excerto parecido."
    return f"{len(excerpts)} excertos encontrados: {short_organizations(excerpts)}."


def verdict_html(verdict: str) -> str:
    css_class, title, meaning = VERDICT_DISPLAY[verdict]
    return (f'<header class="ss-verdict {css_class}" role="status"><span class="ss-badge" aria-hidden="true">'
            f'<span class="ss-icon"></span></span><div><h2>{title}</h2><p>{meaning}</p></div></header>')


def block_html(title: str, body: str, css_class: str = "") -> str:
    return f'<section class="ss-block {css_class}"><h3>{title}</h3><p>{text(body)}</p></section>'


def sources_html(analysis: Analysis) -> str:
    """Alertas citados: organização, data e título; abre-se para ver o excerto e o link para o alerta original."""
    if not analysis.citations:
        empty = '<p class="ss-empty">O modelo não citou nenhum dos alertas consultados.</p>'
        return f'<section class="ss-block"><h3>Fontes</h3>{empty}</section>'
    excerpts_by_id = {excerpt["chunk_id"]: excerpt for excerpt in analysis.excerpts}
    items = []
    for chunk_id in analysis.citations:
        excerpt = excerpts_by_id[chunk_id]
        organization = f"{excerpt['organization']} · {excerpt['publication_date'] or 'sem data'}"
        items.append(
            f'<li><details><summary><span class="ss-org">{text(organization)}</span>'
            f'<span class="ss-title">{text(excerpt["title"])}</span></summary>'
            f'<div class="ss-excerpt"><blockquote>{text(excerpt["text"])}</blockquote>'
            # URL do manifesto de fontes (de confiança), nunca da SMS.
            f'<a href="{text(excerpt["source_url"])}" target="_blank" rel="noopener noreferrer">'
            f'Abrir o alerta original<span class="ss-icon" aria-hidden="true"></span></a>'
            f"</div></details></li>"
        )
    return (f'<section class="ss-block"><h3>Fontes<span class="ss-count">· {len(items)}</span></h3>'
            f'<ul class="ss-sources">{"".join(items)}</ul></section>')


def report_html(analysis: Analysis, elapsed_seconds: float) -> str:
    """O relatório do caso, numa folha: veredicto, porquê, o que fazer, fontes e notas da verificação."""
    parts = [verdict_html(analysis.verdict)]
    if analysis.explanation:
        parts.append(block_html("Porquê", analysis.explanation))
    if analysis.recommendation:
        parts.append(block_html("O que fazer", analysis.recommendation, "ss-action"))
    parts.append(sources_html(analysis))
    notes = [f"Aviso da verificação: {text(warning)}" for warning in analysis.warnings]
    notes.append(f"{config.LLM_NAME} · {len(analysis.excerpts)} alertas consultados · {elapsed_seconds:.1f} s")
    parts.append(f'<footer class="ss-foot">{"<br>".join(notes)}</footer>')
    return f'<article class="ss-report">{"".join(parts)}</article>'


# --- Ecrãs ---------------------------------------------------------------------------------------
INPUT, RUNNING, RESULT = "input", "running", "result"
UNEXPECTED_ERROR_MESSAGE = "Ocorreu um erro no modelo local durante a análise. Tente de novo."
INPUT_SCREEN_ELEMENTS = 9     # ≥ elementos do ecrã de entrada (título, erros, formulário, exemplos, nota)

MODE_ANALYSE, MODE_ARENA, MODE_BAIT = "Analisar SMS", "Arena", "Albertina"
MODE_KEY = "mode"
GPU_GROUP_ANALYSIS, GPU_GROUP_ARENA = "analysis", "arena"
GPU_GROUP_SCAMMER, GPU_GROUP_VICTIM = "scammer", "victim"   # não cabem juntos: cada um na sua vez


@dataclass
class Runtime:
    """Tudo o que vive enquanto o servidor estiver ligado, partilhado por todos os separadores abertos."""

    analyser: SmsAnalyser
    arena: ArenaModels
    bait: BaitConversation
    gpu: GpuModelSwitcher   # só um grupo de modelos na GPU de cada vez
    lock: threading.Lock    # impede duas gerações ao mesmo tempo: o llama-cpp não as aguenta no mesmo modelo

    def prepare_analysis(self) -> None:
        self.gpu.activate(GPU_GROUP_ANALYSIS)

    def prepare_arena(self) -> None:
        self.gpu.activate(GPU_GROUP_ARENA)


@st.cache_resource(show_spinner="A carregar o modelo (só da primeira vez)…")
def load_runtime() -> Runtime:
    """O modelo da análise já fica na GPU (a 1.ª análise não espera por ele); os da arena só quando forem usados."""
    analyser = SmsAnalyser.from_disk()
    arena = build_arena(analyser.searcher)
    scammer_generator, victim_generator = build_scammer_generator(), build_victim_generator()
    gpu = GpuModelSwitcher({GPU_GROUP_ANALYSIS: [analyser.generator], GPU_GROUP_ARENA: arena.generators,
                            GPU_GROUP_SCAMMER: [scammer_generator], GPU_GROUP_VICTIM: [victim_generator]})
    bait = BaitConversation(TakingTurnsGenerator(scammer_generator, lambda: gpu.activate(GPU_GROUP_SCAMMER)),
                            TakingTurnsGenerator(victim_generator, lambda: gpu.activate(GPU_GROUP_VICTIM)))
    return Runtime(analyser, arena, bait, gpu, threading.Lock())


def go(screen: str, sms_text: str | None = None) -> None:
    """Muda de ecrã (e guarda a SMS a analisar). Usado nos botões, antes de a página se redesenhar."""
    st.session_state["screen"] = screen
    if sms_text is not None:
        st.session_state["sms_text"] = sms_text


def input_screen() -> None:
    st.html(HERO)
    if "error" in st.session_state:
        st.error(st.session_state.pop("error"))
    with st.form("sms_form", border=False):
        sms_text = st.text_area("Mensagem recebida", key="sms", max_chars=config.SMS_MAX_CHARS, height=170,
                                placeholder="Cole aqui a mensagem…")
        submitted = st.form_submit_button("Analisar mensagem", type="primary", key="analisar", width="stretch")
    if submitted:
        try:
            go(RUNNING, validate_sms(sms_text))
        except ValueError as error:
            st.error(str(error))
        else:
            st.rerun()
    st.html('<p class="ss-try">Ou experimente com um exemplo</p>')
    for column, (label, example) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(label, type="tertiary", on_click=go, args=(RUNNING, example), width="stretch")
    st.html(NOTE)


def running_screen(runtime: Runtime) -> None:
    """Corre a análise mostrando cada passo real; no fim passa para o ecrã do resultado."""
    sms_text = st.session_state["sms_text"]
    stage = st.empty()
    details: dict[int, str] = {}
    stage.html(stage_html(sms_text, 0, details))
    # O Streamlit só apaga os elementos do ecrã anterior no fim da execução (que aqui demora segundos);
    # ocupar essas posições com elementos vazios tira já a caixa de entrada de baixo dos passos.
    for _ in range(INPUT_SCREEN_ELEMENTS):
        st.empty()

    def show_step(step: str, excerpts: list[dict]) -> None:
        if step == STEP_RETRIEVED:
            details[0] = retrieved_detail(excerpts)
            stage.html(stage_html(sms_text, 1, details))
        elif step == STEP_GENERATED:
            stage.html(stage_html(sms_text, 2, details))

    try:
        with runtime.lock:
            runtime.prepare_analysis()   # depois da arena, o modelo da análise volta à GPU (≈4 s)
            start_time = time.perf_counter()
            st.session_state["analysis"] = runtime.analyser.analyse(sms_text, on_step=show_step)
            st.session_state["elapsed"] = time.perf_counter() - start_time
    except (ValueError, LLMUnavailableError) as error:
        st.session_state["error"] = str(error)     # mostrado no ecrã de entrada, para onde se volta
        go(INPUT)
    except Exception:   # fronteira da interface: um erro inesperado do llama-cpp não pode prender o ecrã da análise
        st.session_state["error"] = UNEXPECTED_ERROR_MESSAGE
        go(INPUT)
    else:
        go(RESULT)
    st.rerun()


def result_screen() -> None:
    st.button("← Analisar outra mensagem", on_click=go, args=(INPUT,), key="voltar")
    st.html(f'<div class="ss-quote"><b>Mensagem analisada</b>{text(st.session_state["sms_text"])}</div>')
    analysis: Analysis = st.session_state["analysis"]
    st.html(report_html(analysis, st.session_state["elapsed"]))
    if analysis.verdict == "fraudulent":
        st.button("Passar à Dona Albertina", key="para_albertina", on_click=hand_over_to_albertina, width="stretch",
                  help="Uma simulação: ela responde a um burlão que continua esta mensagem. Nada é enviado.")


def hand_over_to_albertina() -> None:
    start_from_sms(st.session_state["sms_text"])
    st.session_state[MODE_KEY] = MODE_BAIT


def leave_running_screens() -> None:
    """Mudar de aba interrompe o que estava a correr: cada aba volta ao seu primeiro ecrã, não recomeça."""
    if st.session_state.get("screen") == RUNNING:
        go(INPUT)
    leave_running_duel()
    leave_running_conversation()


def header() -> None:
    st.session_state.setdefault(MODE_KEY, MODE_ANALYSE)
    brand_column, navigation_column = st.columns([2, 3], vertical_alignment="center")
    brand_column.html(brand_html())
    with navigation_column:
        st.segmented_control("Modo", [MODE_ANALYSE, MODE_ARENA, MODE_BAIT], key=MODE_KEY, required=True,
                             label_visibility="collapsed", on_change=leave_running_screens, width="stretch")


def analysis_view(runtime: Runtime) -> None:
    screen = st.session_state.get("screen", INPUT)
    if screen == RUNNING:
        running_screen(runtime)
    elif screen == RESULT and "analysis" in st.session_state:
        # Num só contentor: ao passar para a Albertina, o primeiro elemento da conversa apaga o relatório inteiro.
        with st.container():
            result_screen()
    else:
        input_screen()


def main() -> None:
    st.set_page_config(page_title="ScamSherlock", page_icon=":material/search:", layout="centered")
    st.html(STYLE)
    header()
    if Path.cwd().resolve() != config.ROOT:
        st.warning("Corra `streamlit run app.py` dentro da pasta ScamSherlock: noutra pasta a página "
                   "fica visível na rede local e com telemetria.")
    try:
        runtime = load_runtime()
    except (LLMUnavailableError, FileNotFoundError) as error:
        st.error(str(error))
        st.stop()

    # Os ecrãs ocupam o mesmo contentor, por isso cada um substitui o anterior.
    with st.container():
        mode = st.session_state.get(MODE_KEY, MODE_ANALYSE)
        if mode == MODE_ARENA:
            arena_view(runtime.arena, runtime.prepare_arena, runtime.lock)
        elif mode == MODE_BAIT:
            bait_view(runtime.bait, runtime.lock)
        else:
            analysis_view(runtime)


if __name__ == "__main__":     # o Streamlit corre o ficheiro como __main__; importá-lo (testes) não arranca a página
    main()
