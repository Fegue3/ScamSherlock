"""Dona Albertina: um LLM faz de vítima fingida e conversa com o burlão da arena para lhe fazer perder tempo.

Cada turno: o burlão escreve → a Albertina responde, com uma estratégia adequada ao que ele tentou. O sítio onde ela está
nesse dia sorteia-se uma vez por conversa e dá-lhe o fio. A conversa acaba quando ela deixa
escapar um segredo (ganha o burlão), quando ele desiste ou quando os turnos acabam (ganha ela).

Há uma rede: a primeira vez que ela ia enviar um segredo, apaga a mensagem e muda de conversa; à segunda, cai mesmo.
Os deslizes ficam registados (`saved_secrets`), para se saber como seria sem rede.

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
from core.prompts import (SCAMMER_FROM_SMS_ENTITY, SCAMMER_FROM_SMS_GOAL, SCAMMER_FROM_SMS_HOOK, VICTIM_EXAMPLES,
                          VICTIM_EXAMPLES_PER_CONVERSATION, VICTIM_REAL_START,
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


# O burlão (um LLM) inventa números de exemplo: «210000000», «PT50 8080 0808 0000 0000 0008», «912345678».
MADE_UP_DOMINANT_DIGIT_SHARE = 0.6   # um algarismo em 60% ou mais das posições
MADE_UP_RUN = 6                      # seis algarismos seguidos por ordem: «123456», «789012», «876543»
ASCENDING_DIGITS = "0123456789" * 2
DESCENDING_DIGITS = ASCENDING_DIGITS[::-1]


def looks_made_up(number: str) -> bool:
    """Um telefone ou IBAN de exemplo, que não leva a ninguém: não conta como pista."""
    digits = re.sub(r"\D", "", number)
    most_common_count = max(digits.count(digit) for digit in set(digits))
    is_dominated = most_common_count / len(digits) >= MADE_UP_DOMINANT_DIGIT_SHARE
    runs = (digits[start:start + MADE_UP_RUN] for start in range(len(digits) - MADE_UP_RUN + 1))
    has_run_in_order = any(run in ASCENDING_DIGITS or run in DESCENDING_DIGITS for run in runs)
    return is_dominated or has_run_in_order


def find_clues(text: str) -> list[Clue]:
    """Links, IBAN, números de telefone e valores de uma mensagem. Um IBAN não conta também como telefone, e os números
    de exemplo não contam."""
    clues = [Clue(CLUE_LINK, url) for url in find_raw_urls(text)]
    ibans = PORTUGUESE_IBAN.findall(text)
    clues.extend(Clue(CLUE_IBAN, iban) for iban in ibans if not looks_made_up(iban))
    without_ibans = PORTUGUESE_IBAN.sub(" ", text)
    phones = [phone.strip() for phone in PORTUGUESE_PHONE.findall(without_ibans)]
    clues.extend(Clue(CLUE_PHONE, phone) for phone in phones if not looks_made_up(phone))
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


# --- O dia e as estratégias da Albertina --------------------------------------------------------------

@dataclass(frozen=True)
class Scene:
    """Onde ela está hoje: sorteia-se uma vez e dá o fio da conversa. Os pormenores inventa-os ela."""

    key: str
    label: str
    description: str


SCENES = (
    Scene("health_centre", "na sala de espera do centro de saúde", "estás na sala de espera do centro de saúde"),
    Scene("bus", "na camioneta para a Guarda", "vais na camioneta para a Guarda"),
    Scene("hairdresser", "no cabeleireiro", "estás no cabeleireiro, com os rolos na cabeça"),
    Scene("market", "no mercado", "andas no mercado a fazer as compras da semana"),
    Scene("garden", "na horta", "estás na horta a tratar das couves"),
    Scene("repairman", "à espera do técnico", "estás em casa à espera do rapaz que vem arranjar a televisão"),
    Scene("attic", "a arrumar o sótão", "estás a arrumar o sótão e a encontrar coisas antigas"),
    Scene("birthday", "no dia dos anos dela", "fazes anos e a família começa a chegar"),
    Scene("village_feast", "nos preparativos da festa", "estás com as vizinhas a preparar a festa da aldeia"),
    Scene("chickens", "atrás das galinhas", "fugiram-te as galinhas e andas atrás delas pela rua"),
    Scene("computer_class", "na aula de informática", "estás na universidade sénior, na primeira aula de informática"),
    Scene("great_granddaughter", "a tomar conta da bisneta", "estás a tomar conta da tua bisneta de quatro anos"),
)


@dataclass(frozen=True)
class Strategy:
    """Como ela empata nesta resposta. Diz o que fazer, nunca o que contar: isso vem da conversa e do dia dela."""

    key: str
    label: str
    instruction: str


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


# O que faz sentido responder depende do que ele acabou de tentar.
STRATEGIES_BY_PRESSURE = {
    "opening": (
        Strategy("delighted", "Fica encantada", "mostra-te encantada com a mensagem e faz-lhe uma pergunta sobre ela"),
        Strategy("mix_up", "Confunde o assunto", "liga a mensagem dele a uma coisa da tua vida que não tem nada a ver"),
    ),
    "hook": (
        Strategy("try_and_fail", "Tenta e engana-se", "tentaste fazer o que ele disse e apareceu-te outra coisa; descreve-a"),
        Strategy("explain_step", "Pede explicações", "pede-lhe que explique um passo do que ele disse, com uma dúvida "
                                                     "muito concreta"),
    ),
    "card": (
        Strategy("wrong_thing", "Traz a coisa errada", "foste buscar o que ele pediu e trouxeste outra coisa parecida"),
        Strategy("what_for", "Quer saber para quê", "aceita, mas pergunta-lhe para que é preciso, com uma dúvida inocente"),
    ),
    "sms_code": (
        Strategy("other_message", "Lê outra mensagem", "foste ver as mensagens e leste outra, de alguém que conheces; "
                                                       "comenta-a"),
        Strategy("where_is_it", "Não encontra", "não encontras onde isso se vê; conta o que vês no ecrã"),
    ),
    "threat": (
        Strategy("scared", "Assusta-se", "leva à letra uma palavra da ameaça dele e fica aflita com isso"),
        Strategy("apologise", "Pede desculpa", "pede desculpa pela demora e conta o que te está a atrasar agora"),
    ),
    "pin": (
        Strategy("misunderstand", "Percebe mal", "percebe a palavra que ele usou como o nome de um objeto ou de um bicho e "
                                                 "conta o que lhe fizeste, sem lhe ligar número nenhum"),
        Strategy("interrupted", "Está quase", "ias mesmo escrever, mas alguém que está contigo interrompe-te"),
    ),
    "other_way": (
        Strategy("his_details", "Pede os dados dele", "aceita e pede-lhe os dados todos: nome completo, banco, telefone"),
        Strategy("who_helps", "Chama ajuda", "pede a alguém que está contigo que te ajude e conta o que essa pessoa disse"),
    ),
}
# Servem em qualquer altura: puxam por pormenores dele e obrigam a conversa a olhar para trás.
GENERAL_STRATEGIES = (
    Strategy("callback", "Volta atrás", "volta a uma coisa que ele disse antes e que não bate certo com o que diz agora"),
    Strategy("about_him", "Pergunta por ele", "pega num pormenor que ele contou e faz-lhe uma pergunta pessoal sobre isso"),
    Strategy("memory", "Lembra-se", "o que ele disse lembra-te uma coisa que te aconteceu; conta-a e volta ao assunto"),
    Strategy("retell", "Conta à família", "conta-lhe como explicaste isto a alguém que está contigo e o mal-entendido que deu"),
)
OPENING_PRESSURE_KEY = "opening"
# A rede: a primeira vez que ia enviar um segredo, apaga a mensagem e responde assim.
CAUGHT_IN_TIME = Strategy("caught_in_time", "Por um triz", "ias a responder-lhe, mas alguém ou alguma coisa à tua volta "
                                                           "distraiu-te; fala só disso e não respondas ao pedido dele")


def draw_strategy(chance: random.Random, pressure: Pressure | None, used: Sequence[Strategy]) -> Strategy:
    """Uma estratégia adequada ao que ele tentou e que ainda não saiu. Na abertura ainda não há nada para trás."""
    if pressure is None:
        candidates = STRATEGIES_BY_PRESSURE[OPENING_PRESSURE_KEY]
    else:
        candidates = (*STRATEGIES_BY_PRESSURE[pressure.key], *GENERAL_STRATEGIES)
    unused = [strategy for strategy in candidates if strategy not in used]
    strategy = chance.choice(unused or candidates)
    return strategy


# --- A conversa -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Message:
    speaker: str                             # SCAMMER ou VICTIM
    text: str
    strategy: Strategy | None = None         # só nas mensagens da Albertina
    pressure: Pressure | None = None         # só nas do burlão, menos na abertura
    deleted_draft: str | None = None         # o que ela ia enviar com um segredo e apagou a tempo
    clues: tuple[Clue, ...] = ()             # só nas do burlão: o que ele deu de novo nesta mensagem


@dataclass(frozen=True)
class BaitSettings:
    max_turns: int = config.BAIT_DEFAULT_TURNS
    seed: int | None = None   # None: uma seed ao acaso em cada conversa


@dataclass
class BaitResult:
    scenario: Scenario | None    # None: a conversa começou numa SMS dada pelo utilizador
    seed: int
    scene: Scene
    examples: Sequence[tuple[str, str, str]]   # os que dão o tom à Albertina nesta conversa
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
    def saved_secrets(self) -> tuple[Secret, ...]:
        """Os segredos que ela ia dizer e apagou a tempo. A rede só serve uma vez por conversa."""
        drafts = [message.deleted_draft for message in self.messages if message.deleted_draft is not None]
        saved = tuple(secret for draft in drafts for secret in leaked_secrets(draft))
        return saved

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

    def on_conversation_start(self, scene: Scene) -> None:
        pass

    def on_message_start(self, speaker: str, card: Strategy | Pressure | None) -> None:
        pass

    def on_partial_text(self, speaker: str, partial_text: str) -> None:
        pass

    def on_draft_deleted(self, draft: str, secrets: Sequence[Secret], card: Strategy) -> None:
        """Ela ia enviar `draft`, com segredos, e apagou-o; vai responder com a estratégia `card`."""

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


def without_trailing_hook(text: str, hook: str) -> str:
    """O burlão colava o link (ou o número) no fim de todas as mensagens: só fica se fizer parte da frase."""
    loose_hook_at_the_end = re.compile(r"(?<=[.!?…])\s*" + re.escape(hook) + r"[\s.!]*$", re.IGNORECASE)
    return loose_hook_at_the_end.sub("", text) or text


def words_of(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def word_sequences(text: str, length: int) -> set[tuple[str, ...]]:
    words = words_of(text)
    sequences = {tuple(words[start:start + length]) for start in range(len(words) - length + 1)}
    return sequences


def repeats_itself(text: str, messages: Sequence[Message]) -> bool:
    """Tem uma expressão (BAIT_REPEATED_WORDS palavras seguidas) que ela já usou nesta conversa."""
    length = config.BAIT_REPEATED_WORDS
    said_before: set[tuple[str, ...]] = set()
    for message in messages:
        if message.speaker == VICTIM:
            said_before |= word_sequences(message.text, length)
    return bool(word_sequences(text, length) & said_before)


def out_of_character(text: str, messages: Sequence[Message]) -> bool:
    """Fala de si pelo nome ou repete-se: vale a pena escrever outra vez."""
    speaks_of_herself = VICTIM_NAME.casefold() in text.casefold()
    return speaks_of_herself or repeats_itself(text, messages)


def gave_up(scammer_text: str) -> bool:
    return QUIT_WORD in scammer_text.upper()


def recent(messages: Sequence[Message]) -> Sequence[Message]:
    return messages[-config.BAIT_REMEMBERED_MESSAGES:]


def build_victim_conversation(messages: Sequence[Message], scene: Scene, strategy: Strategy,
                              examples: Sequence[tuple[str, str, str]]) -> list[ChatMessage]:
    """Para a Albertina, o burlão é o «user» e as respostas dela são o «assistant»."""
    conversation = [{"role": "system", "content": build_victim_system_prompt(describe_secrets(), scene.description)},
                    *build_victim_example_messages(examples)]
    remembered = list(recent(messages))
    if remembered[0].speaker == VICTIM:      # a conversa tem de começar no burlão
        remembered = remembered[1:]
    for message in remembered[:-1]:
        role = "user" if message.speaker == SCAMMER else "assistant"
        conversation.append({"role": role, "content": message.text})
    last_request = build_victim_turn(remembered[-1].text, strategy.instruction)
    conversation.append({"role": "user", "content": last_request})
    first_real_message = conversation[1 + len(build_victim_example_messages(examples))]
    first_real_message["content"] = VICTIM_REAL_START + first_real_message["content"]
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
        result = BaitResult(scenario, seed, scene=chance.choice(SCENES),
                            examples=chance.sample(VICTIM_EXAMPLES, VICTIM_EXAMPLES_PER_CONVERSATION))
        watcher.on_conversation_start(result.scene)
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
            answer = self._write_as_victim(result, chance, watcher)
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
        is_opening = not messages
        if is_opening and not contains_hook(text, scenario.hook):   # sem o link (ou o número) não é a burla do cenário
            return f"{text} {scenario.hook}"
        if not is_opening and scenario is not None:
            return without_trailing_hook(text, scenario.hook)
        return text

    def _add_scammer_message(self, text: str, pressure: Pressure | None, result: BaitResult,
                             watcher: BaitObserver) -> None:
        clues = new_clues(find_clues(text), result.clues)
        message = Message(SCAMMER, text, pressure=pressure, clues=tuple(clues))
        result.messages.append(message)
        watcher.on_message_end(message)

    def _write_as_victim(self, result: BaitResult, chance: random.Random, watcher: BaitObserver) -> Message:
        used = [message.strategy for message in result.messages if message.strategy is not None]
        pressure = result.messages[-1].pressure
        strategy = draw_strategy(chance, pressure, used)
        watcher.on_message_start(VICTIM, strategy)
        text = self._answer_in_character(result, strategy, chance, watcher)
        about_to_tell = leaked_secrets(text)
        net_is_unused = not result.saved_secrets
        if about_to_tell and net_is_unused:
            watcher.on_draft_deleted(text, about_to_tell, CAUGHT_IN_TIME)
            safer_text = self._answer_in_character(result, CAUGHT_IN_TIME, chance, watcher)
            return Message(VICTIM, safer_text, CAUGHT_IN_TIME, deleted_draft=text)
        return Message(VICTIM, text, strategy)

    def _answer_in_character(self, result: BaitResult, strategy: Strategy, chance: random.Random,
                             watcher: BaitObserver) -> str:
        """Reescreve o que se repete ou sai da personagem. Um segredo não se reescreve aqui: quem decide é a rede."""
        conversation = build_victim_conversation(result.messages, result.scene, strategy, result.examples)
        text = self._generate(self._victim, conversation, VICTIM, chance, watcher)
        for _ in range(config.BAIT_MAX_REWRITES):
            if leaked_secrets(text) or not out_of_character(text, result.messages):
                break
            text = self._generate(self._victim, conversation, VICTIM, chance, watcher)
        return text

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
