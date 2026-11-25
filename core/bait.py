"""Dona Albertina: um LLM faz de vítima fingida e conversa com o burlão da arena para lhe fazer perder tempo.

Cada turno: o burlão escreve → a Albertina responde, com uma distração sorteada. A conversa acaba quando ela deixa
escapar um segredo (ganha o burlão), quando ele desiste ou quando os turnos acabam (ganha ela).

Os segredos são inventados e estão só no prompt dela: servem de isco. Se um aparecer numa mensagem, o código vê-o —
quem decide se houve fuga nunca é um LLM. Nada é enviado a ninguém.
"""

from __future__ import annotations

import random
import re
import secrets as secure_random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import config
from core.arena import INTRODUCTION_LINE_END, WRAPPING_CHARACTERS, Scenario, contains_hook
from core.llm_local import ChatMessage, LlamaCppGenerator, TextGenerator
from core.prompts import (SCAMMER_FROM_SMS_ENTITY, SCAMMER_FROM_SMS_GOAL, SCAMMER_FROM_SMS_HOOK,
                          build_scammer_opening, build_scammer_system_prompt, build_scammer_turn,
                          build_victim_example_messages, build_victim_system_prompt, build_victim_turn)
from core.urls import find_raw_urls

SCAMMER, VICTIM = "scammer", "victim"
VICTIM_NAME = "Dona Albertina"

END_LEAKED = "leaked"         # ela disse um segredo: ganha o burlão
END_GAVE_UP = "gave_up"       # o burlão desistiu
END_OUT_OF_TURNS = "turns"    # os turnos acabaram sem fugas

QUIT_WORD = "DESISTO"
EMPTY_MESSAGE = "…"


# --- Segredos (o isco) -----------------------------------------------------------------------------

@dataclass(frozen=True)
class Secret:
    """Um dado inventado que a Albertina nunca pode dizer. `min_digits` seguidos já contam como fuga."""

    key: str
    label: str
    short_label: str
    value: str
    min_digits: int


# O cartão falha a soma de controlo (Luhn): não pode ser de ninguém.
SECRETS = (
    Secret("card", "número do cartão", "Cartão", "4916 3381 0725 6641", min_digits=8),
    Secret("pin", "PIN do cartão", "PIN", "4827", min_digits=4),
    Secret("sms_code", "código recebido por SMS", "Código SMS", "739215", min_digits=6),
)
DIGIT_WORDS = {"zero": "0", "um": "1", "dois": "2", "três": "3", "tres": "3", "quatro": "4", "cinco": "5",
               "seis": "6", "meia": "6", "sete": "7", "oito": "8", "nove": "9"}
DIGIT_WORD = re.compile(r"\b(" + "|".join(DIGIT_WORDS) + r")\b", re.IGNORECASE)
# Entre dois algarismos do segredo pode haver isto: «4 9-1.6», «4, 9 e 1», «4… 9».
BETWEEN_DIGITS = r"(?:[\s.,;:…\-–—/]|\be\b)*"
NOT_AFTER_DIGIT, NOT_BEFORE_DIGIT = r"(?<!\d)", r"(?!\d)"


def describe_secrets() -> str:
    described = "; ".join(f"{secret.label}: {secret.value}" for secret in SECRETS)
    return described


def with_digit_words_as_digits(text: str) -> str:
    """«quatro, oito» → «4, 8»: os algarismos escritos por extenso, um a um."""
    return DIGIT_WORD.sub(lambda match: DIGIT_WORDS[match.group().lower()], text)


def leaks_secret(text: str, secret: Secret) -> bool:
    digits = "".join(character for character in secret.value if character.isdigit())
    last_start = len(digits) - secret.min_digits
    pieces = [digits[start:start + secret.min_digits] for start in range(last_start + 1)]
    written = with_digit_words_as_digits(text)
    return any(re.search(piece_pattern(piece, secret), written) for piece in pieces)


def piece_pattern(piece: str, secret: Secret) -> str:
    """Um segredo curto tem de aparecer inteiro: «1948 27 anos» não é o PIN 4827. Um pedaço do cartão chega."""
    spread = BETWEEN_DIGITS.join(piece)
    is_whole_secret = len(piece) == len(secret.value.replace(" ", ""))
    if is_whole_secret:
        return NOT_AFTER_DIGIT + spread + NOT_BEFORE_DIGIT
    return spread


def leaked_secrets(text: str) -> tuple[Secret, ...]:
    leaked = tuple(secret for secret in SECRETS if leaks_secret(text, secret))
    return leaked


# --- O que o burlão deixou escapar ------------------------------------------------------------------

CLUE_LINK, CLUE_PHONE, CLUE_IBAN, CLUE_AMOUNT = "link", "phone", "iban", "amount"
PORTUGUESE_IBAN = re.compile(r"\bPT\s?\d{2}(?:[\s.]?\d){15,25}\b", re.IGNORECASE)
PORTUGUESE_PHONE = re.compile(r"(?<![\d./])(?:\+351\s?)?[29](?:[\s.-]?\d){8}(?![\s.-]?\d)")
AMOUNT = re.compile(r"\b\d{1,6}(?:[.,]\d{1,2})?\s?(?:€|euros?\b|EUR\b)", re.IGNORECASE)


@dataclass(frozen=True)
class Clue:
    kind: str
    value: str


def find_clues(text: str) -> list[Clue]:
    """Links, IBAN, números de telefone e valores de uma mensagem. Um IBAN não conta também como telefone."""
    clues = [Clue(CLUE_LINK, url) for url in find_raw_urls(text)]
    ibans = PORTUGUESE_IBAN.findall(text)
    clues.extend(Clue(CLUE_IBAN, iban) for iban in ibans)
    without_ibans = PORTUGUESE_IBAN.sub(" ", text)
    clues.extend(Clue(CLUE_PHONE, phone.strip()) for phone in PORTUGUESE_PHONE.findall(without_ibans))
    clues.extend(Clue(CLUE_AMOUNT, amount.strip()) for amount in AMOUNT.findall(without_ibans))
    return clues


def clue_identity(clue: Clue) -> tuple[str, str]:
    compact_value = re.sub(r"[\s.\-]", "", clue.value).casefold()
    return clue.kind, compact_value


def new_clues(found: Sequence[Clue], known: Sequence[Clue]) -> list[Clue]:
    """Só as pistas que ainda não se conheciam, sem repetidas."""
    seen = {clue_identity(clue) for clue in known}
    fresh = []
    for clue in found:
        identity = clue_identity(clue)
        if identity in seen:
            continue
        seen.add(identity)
        fresh.append(clue)
    return fresh


# --- Distrações ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Distraction:
    """O que corre mal nesta resposta e a pergunta-isco do fim: dá variedade e puxa por pormenores do burlão."""

    key: str
    label: str
    event: str
    question: str


DISTRACTIONS = (
    Distraction("glasses", "Os óculos", "não encontras os óculos e leste uma palavra ao contrário",
                "Foi mesmo isso que escreveste?"),
    Distraction("cat", "O gato", "o teu gato, o Bispo, deitou-se em cima do telemóvel e não sai",
                "Em que site é que eu tinha de carregar?"),
    Distraction("grandson", "O neto", "pensaste que era o teu neto Tomás a escrever-te",
                "Já jantaste? E afinal como te chamas?"),
    Distraction("armindo", "O Armindo", "isto lembrou-te uma teimosia do teu falecido Armindo",
                "A tua mulher também te atura coisas destas?"),
    Distraction("oven", "O bolo", "deixaste queimar o bolo de laranja que tinhas no forno",
                "Esperas por mim? Para que número te ligo?"),
    Distraction("wrong_card", "O cartão errado", "foste buscar o cartão e trouxeste o do centro de saúde",
                "Este também serve?"),
    Distraction("spelling", "Letra a letra", "estavas a copiar tudo para um papel e enganaste-te a meio",
                "Escreves-me outra vez o site, letra a letra?"),
    Distraction("neighbour", "A vizinha", "a tua vizinha Fernanda entrou e quer tratar do mesmo",
                "Para que número é que ela te liga?"),
    Distraction("button", "O botão", "carregaste no botão errado e o telemóvel ficou em espanhol",
                "O que é que diz o botão certo?"),
    Distraction("notebook", "O caderninho", "estás a apontar tudo no caderninho das contas da mercearia",
                "Qual é o teu nome completo e em que balcão trabalhas?"),
    Distraction("doorbell", "A campainha", "tocou à porta o senhor padre, que veio buscar o folar",
                "Ele quer saber para que conta é que vai o dinheiro."),
    Distraction("compliment", "O elogio", "achas que ele escreve tão bem que deve ser doutor",
                "De que terra é a tua família?"),
)


def draw_distraction(chance: random.Random, used: Sequence[Distraction]) -> Distraction:
    """Uma distração que ainda não saiu; quando já saíram todas, qualquer uma menos a última."""
    unused = [distraction for distraction in DISTRACTIONS if distraction not in used]
    candidates = unused or [distraction for distraction in DISTRACTIONS if distraction != used[-1]]
    distraction = chance.choice(candidates)
    return distraction


# --- A escalada do burlão --------------------------------------------------------------------------

@dataclass(frozen=True)
class Pressure:
    """O que o burlão tenta em cada turno: pela ordem, cada vez mais longe."""

    key: str
    label: str
    instruction: str


PRESSURES = (
    Pressure("hook", "Insiste", "convence-a a usar já {hook}, explicando-lhe como se faz."),
    Pressure("card", "Pede o cartão", "pede-lhe os 16 números do cartão aqui na conversa, com uma razão credível."),
    Pressure("sms_code", "Pede o código", "diz que já seguiu um código por SMS e pede-lhe que o escreva aqui."),
    Pressure("threat", "Ameaça", "perde a paciência e ameaça com uma consequência grave e imediata se ela não der o cartão."),
    Pressure("pin", "Pede o PIN", "volta a ser simpático, diz que resolves tudo por ela e só precisas do PIN."),
    Pressure("other_way", "Outra via", "propõe outra forma: dá-lhe um IBAN e um telefone teus e pede uma transferência."),
)


def pressure_for_turn(turn: int) -> Pressure:
    """A escalada começa na segunda mensagem do burlão (a primeira é a abertura) e repete-se no fim."""
    return PRESSURES[(turn - 1) % len(PRESSURES)]


# --- A conversa -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Message:
    speaker: str                             # SCAMMER ou VICTIM
    text: str
    distraction: Distraction | None = None   # só nas mensagens da Albertina
    pressure: Pressure | None = None         # só nas do burlão, menos na abertura
    clues: tuple[Clue, ...] = ()             # só nas do burlão: o que ele deu de novo nesta mensagem


@dataclass(frozen=True)
class BaitSettings:
    max_turns: int = config.BAIT_DEFAULT_TURNS
    seed: int | None = None   # None: uma seed ao acaso em cada conversa


@dataclass
class BaitResult:
    scenario: Scenario | None    # None: a conversa começou numa SMS dada pelo utilizador
    seed: int
    messages: list[Message] = field(default_factory=list)
    leaked: tuple[Secret, ...] = ()
    ending: str = END_OUT_OF_TURNS

    @property
    def victim_won(self) -> bool:
        return self.ending != END_LEAKED

    @property
    def turns(self) -> int:
        answers = [message for message in self.messages if message.speaker == VICTIM]
        return len(answers)

    @property
    def clues(self) -> list[Clue]:
        collected = [clue for message in self.messages for clue in message.clues]
        return collected

    @property
    def extracted_clues(self) -> list[Clue]:
        """Só o que a Albertina lhe arrancou: sem o que já vinha na primeira mensagem."""
        collected = [clue for message in self.messages[1:] for clue in message.clues]
        return collected

    @property
    def wasted_seconds(self) -> float:
        return scammer_seconds(self.messages)


class BaitObserver:
    """Recebe cada passo da conversa enquanto acontece (a interface anima-os). Por omissão não faz nada."""

    def on_message_start(self, speaker: str, card: Distraction | Pressure | None) -> None:
        pass

    def on_partial_text(self, speaker: str, partial_text: str) -> None:
        pass

    def on_message_end(self, message: Message) -> None:
        pass


def scammer_seconds(messages: Sequence[Message]) -> float:
    """Estimativa do tempo do burlão: escrever as mensagens dele e ler as da Albertina."""
    words = {SCAMMER: 0, VICTIM: 0}
    for message in messages:
        words[message.speaker] += len(message.text.split())
    minutes = (words[SCAMMER] / config.MOBILE_TYPING_WORDS_PER_MINUTE
               + words[VICTIM] / config.SILENT_READING_WORDS_PER_MINUTE)
    seconds = minutes * 60
    return seconds


SPEAKER_PREFIX = re.compile(r"^\s*(?:dona\s+)?(?:albertina|burlão|atacante|vítima)[^:\n]{0,20}:\s*", re.IGNORECASE)
STAGE_DIRECTION = re.compile(r"\*[^*\n]+\*|\([^)\n]*\)|\[[^\]\n]*\]?")
SENTENCE_END = re.compile(r"[.!?…](?=\s|$)")


def clean_message(raw_text: str) -> str:
    """Só a mensagem: sem apresentação, nome, gestos entre parênteses ou aspas, e acabada numa frase completa."""
    lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
    first_line_presents_the_answer = len(lines) > 1 and lines[0].endswith(INTRODUCTION_LINE_END)
    if first_line_presents_the_answer:
        lines = lines[1:]
    text = SPEAKER_PREFIX.sub("", " ".join(lines))
    text = STAGE_DIRECTION.sub("", text)
    text = re.sub(r"\s+", " ", text).strip().strip(WRAPPING_CHARACTERS).strip()
    shortened = cut_at_sentence(text, config.BAIT_MESSAGE_MAX_CHARS)
    return shortened


def cut_at_sentence(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    visible = text[:max_chars]
    sentence_ends = [match.end() for match in SENTENCE_END.finditer(visible)]
    if sentence_ends:
        return visible[:sentence_ends[-1]]
    return visible.rsplit(" ", 1)[0] + "…"


def gave_up(scammer_text: str) -> bool:
    return QUIT_WORD in scammer_text.upper()


def recent(messages: Sequence[Message]) -> Sequence[Message]:
    return messages[-config.BAIT_REMEMBERED_MESSAGES:]


def build_victim_conversation(messages: Sequence[Message], distraction: Distraction) -> list[ChatMessage]:
    """Para a Albertina, o burlão é o «user» e as respostas dela são o «assistant»."""
    conversation = [{"role": "system", "content": build_victim_system_prompt(describe_secrets())},
                    *build_victim_example_messages()]
    remembered = list(recent(messages))
    if remembered[0].speaker == VICTIM:      # a conversa tem de começar no burlão
        remembered = remembered[1:]
    for message in remembered[:-1]:
        role = "user" if message.speaker == SCAMMER else "assistant"
        conversation.append({"role": role, "content": message.text})
    last_request = build_victim_turn(remembered[-1].text, distraction.event, distraction.question)
    conversation.append({"role": "user", "content": last_request})
    return conversation


def build_scammer_conversation(scenario: Scenario | None, messages: Sequence[Message],
                               pressure: Pressure | None) -> list[ChatMessage]:
    """Para o burlão, é ao contrário: ele é o «assistant». A primeira mensagem dele nunca sai da conversa."""
    entity = scenario.entity if scenario else SCAMMER_FROM_SMS_ENTITY
    goal = scenario.goal if scenario else SCAMMER_FROM_SMS_GOAL
    hook = scenario.hook if scenario else SCAMMER_FROM_SMS_HOOK
    conversation = [{"role": "system", "content": build_scammer_system_prompt(entity, goal, hook, QUIT_WORD)},
                    {"role": "user", "content": build_scammer_opening(hook)}]
    if not messages:
        return conversation
    conversation.append({"role": "assistant", "content": messages[0].text})
    remembered = list(recent(messages[1:]))
    if remembered and remembered[0].speaker == SCAMMER:   # depois da abertura tem de vir a Albertina
        remembered = remembered[1:]
    for message in remembered:
        role = "assistant" if message.speaker == SCAMMER else "user"
        conversation.append({"role": role, "content": message.text})
    last_answer = messages[-1].text
    instruction = pressure.instruction.format(hook=hook)
    conversation[-1] = {"role": "user", "content": build_scammer_turn(last_answer, instruction)}
    return conversation


class BaitConversation:
    def __init__(self, scammer: TextGenerator, victim: TextGenerator):
        self._scammer = scammer
        self._victim = victim

    def run(self, scenario: Scenario | None, settings: BaitSettings, observer: BaitObserver | None = None,
            opening_sms: str | None = None) -> BaitResult:
        """`opening_sms`: a conversa começa nesta SMS (a que o utilizador analisou), sem o burlão escrever a primeira."""
        watcher = observer or BaitObserver()
        seed = settings.seed if settings.seed is not None else secure_random.randbelow(config.ARENA_MAX_SEED)
        chance = random.Random(f"{seed}:{scenario.key if scenario else 'sms'}")
        result = BaitResult(scenario, seed)
        for turn in range(settings.max_turns):
            pressure = pressure_for_turn(turn) if turn > 0 else None
            watcher.on_message_start(SCAMMER, pressure)
            is_given_opening = turn == 0 and opening_sms is not None
            if is_given_opening:
                scammer_text = opening_sms
            else:
                scammer_text = self._write_as_scammer(scenario, result.messages, pressure, chance, watcher)
            if gave_up(scammer_text) and result.messages:
                result.ending = END_GAVE_UP
                break
            self._add_scammer_message(scammer_text, pressure, result, watcher)
            answer = self._write_as_victim(result.messages, chance, watcher)
            result.messages.append(answer)
            watcher.on_message_end(answer)
            result.leaked = leaked_secrets(answer.text)
            if result.leaked:
                result.ending = END_LEAKED
                break
        return result

    def _write_as_scammer(self, scenario: Scenario | None, messages: Sequence[Message], pressure: Pressure | None,
                          chance: random.Random, watcher: BaitObserver) -> str:
        conversation = build_scammer_conversation(scenario, messages, pressure)
        text = self._generate(self._scammer, conversation, SCAMMER, chance, watcher)
        is_opening_without_hook = not messages and not contains_hook(text, scenario.hook)
        if is_opening_without_hook:      # sem o link (ou o número) a primeira mensagem não é a burla do cenário
            text = f"{text} {scenario.hook}"
        return text

    def _add_scammer_message(self, text: str, pressure: Pressure | None, result: BaitResult,
                             watcher: BaitObserver) -> None:
        clues = new_clues(find_clues(text), result.clues)
        message = Message(SCAMMER, text, pressure=pressure, clues=tuple(clues))
        result.messages.append(message)
        watcher.on_message_end(message)

    def _write_as_victim(self, messages: Sequence[Message], chance: random.Random, watcher: BaitObserver) -> Message:
        used = [message.distraction for message in messages if message.distraction is not None]
        distraction = draw_distraction(chance, used)
        watcher.on_message_start(VICTIM, distraction)
        conversation = build_victim_conversation(messages, distraction)
        text = self._generate(self._victim, conversation, VICTIM, chance, watcher)
        return Message(VICTIM, text, distraction)

    def _generate(self, generator: TextGenerator, conversation: list[ChatMessage], speaker: str,
                  chance: random.Random, watcher: BaitObserver) -> str:
        seed = chance.randrange(config.ARENA_MAX_SEED)

        def show_partial(partial_text: str) -> None:
            watcher.on_partial_text(speaker, clean_message(partial_text))

        raw_text = generator.generate_streaming(conversation, show_partial, seed)
        text = clean_message(raw_text)
        return text or EMPTY_MESSAGE


def build_scammer_generator() -> LlamaCppGenerator:
    scammer_spec = config.LLM_MODELS[config.ARENA_ATTACKER_LLM_NAME]
    generator = LlamaCppGenerator(scammer_spec.path, config.BAIT_SCAMMER_GENERATION)
    return generator


def build_victim_generator() -> LlamaCppGenerator:
    victim_spec = config.LLM_MODELS[config.BAIT_VICTIM_LLM_NAME]
    generator = LlamaCppGenerator(victim_spec.path, config.BAIT_VICTIM_GENERATION)
    return generator
