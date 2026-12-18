"""Multilingual (kk/ru/en) normaliser + tokenizer for BM25.

Light by design: lowercasing, unicode word split, stop-words and a "stemming-lite"
suffix stripper. Kazakh letters (әғқңөұүһі) are preserved, never folded to Russian ones.
"""

from __future__ import annotations

import re
import unicodedata

from agentops.core.lang import KAZAKH_LETTERS
from agentops.core.types import Language

__all__ = [
    "STOP_WORDS",
    "normalize",
    "stem",
    "tokenize",
]

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_KK_LOWER = frozenset(ch for ch in KAZAKH_LETTERS if ch.islower())
_MIN_STEM = 3
_KK_VOWELS = frozenset("аәеиоөуұүыіэюя")
_KK_VOICELESS = frozenset("кқпстфхцчшщһ")


def _words(block: str) -> list[str]:
    return block.split()


STOP_WORDS: dict[Language, frozenset[str]] = {
    Language.EN: frozenset(
        _words("""a an the and or but if of to in on at by for with from as is are was were be been
        being am do does did have has had i me my we our you your he she it its they them their
        this that these those what which who whom how when where why can could would should
        will shall may might must not no yes so than then there here about into over under up
        down out please hi hello thanks thank just also any some all more most very""")
    ),
    Language.RU: frozenset(
        _words("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
        только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже
        или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они
        тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под
        будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем
        чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после
        над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо
        свою этой перед иногда лучше чуть том нельзя такой им более всегда конечно всю между
        это мою мои здравствуйте привет пожалуйста спасибо подскажите скажите""")
    ),
    Language.KK: frozenset(
        _words("""және мен бен пен да де та те ма ме ба бе па пе ғой қой ғана тек бұл сол осы
        ол олар біз сіз сен мен менің сіздің біздің оның олардың не неге қалай қандай
        қашан қайда кім
        қай неше бар жоқ иә емес үшін туралы бойынша дейін арқылы сияқты сәлем сәлеметсіз
        рахмет өтінемін айтыңызшы ше әлі енді тағы немесе бірақ егер онда және де""")
    ),
}
_ALL_STOP_WORDS = frozenset().union(*STOP_WORDS.values())

# Longest suffixes first; a single pass is enough for ru/en, kk is stripped iteratively.
_EN_SUFFIXES = (
    "izations",
    "ization",
    "ations",
    "ation",
    "ments",
    "ment",
    "ness",
    "ings",
    "ing",
    "edly",
    "ies",
    "ied",
    "ers",
    "er",
    "ed",
    "es",
    "ly",
    "s",
)
_RU_SUFFIXES = tuple(
    sorted(
        _words("""иями ями ами ением ениями ений ение ения ению ости ость остью ого его ому ему ыми
        ими ывают ивают ают яют ется ются ается яется ться тся ешь ете ить ать ять ует уют
        ала ила ыла ела али или
        ыли ели ой ей ий ый ая яя ое ее ые ие ую юю ах ях ам ям ом ем ов ев ию ия ье ья а я о е
        ы и у ю ь й"""),
        key=len,
        reverse=True,
    )
)
_KK_SUFFIXES = tuple(
    sorted(
        _words("""лардың лердің дардың дердің тардың тердің ларға лерге дарға дерге тарға терге
        лары лері дары дері тары тері лар лер дар дер тар тер ның нің дың дің тың тің
        нан нен дан ден тан тен ға ге қа ке нда нде да де та те ны ні ды ді ты ті
        мен бен пен сын сін ын ін сы сі ыңыз іңіз ымыз іміз ым ім ың ің ған ген қан кен
        атын етін йтын йтін ады еді ды ді ып іп у ы і"""),
        key=len,
        reverse=True,
    )
)


def normalize(text: str) -> str:
    """NFC + lowercase + ``ё`` -> ``е``; Kazakh letters are kept as-is."""
    return unicodedata.normalize("NFC", text).lower().replace("ё", "е")


def _is_latin(token: str) -> bool:
    return all(ch.isascii() for ch in token)


def _strip_once(token: str, suffixes: tuple[str, ...], min_stem: int) -> str:
    for suf in suffixes:
        if token.endswith(suf) and len(token) - len(suf) >= min_stem:
            return token[: -len(suf)]
    return token


def _stem_en(token: str) -> str:
    if token.endswith("ss") or len(token) <= _MIN_STEM:
        return token
    if token.endswith(("ies", "ied")) and len(token) > _MIN_STEM + 2:
        return token[:-3] + "y"
    stemmed = _strip_once(token, _EN_SUFFIXES, _MIN_STEM)
    # "submitted" -> "submitt" -> "submit" so it meets "submit"
    doubled = len(stemmed) > _MIN_STEM and stemmed[-1] == stemmed[-2]
    if stemmed != token and doubled and stemmed[-1] not in "aeiouls":
        stemmed = stemmed[:-1]
    return stemmed


def _kk_fits(stem_: str, suffix: str) -> bool:
    """Kazakh suffix allomorphs depend on the stem's last sound; reject impossible splits.

    E.g. "резиденті" is резидент+і (possessive), not резиден+ті: "ті" needs a voiceless stem end.
    """
    last, first = stem_[-1], suffix[0]
    if first in "тқкп":
        return last in _KK_VOICELESS
    if first in "дғгб":
        return last not in _KK_VOICELESS
    if first == "л":
        return last in _KK_VOWELS or last in "рйу"
    if first == "н":
        return last in _KK_VOWELS or last in "мнң"
    if first == "с":
        return last in _KK_VOWELS
    if first in _KK_VOWELS and first != "у":
        return last not in _KK_VOWELS
    return True


def _stem_kk(token: str) -> str:
    # agglutinative: peel up to three suffix layers (case <- possessive <- plural)
    for _ in range(3):
        for suf in _KK_SUFFIXES:
            if (
                token.endswith(suf)
                and len(token) - len(suf) >= _MIN_STEM
                and _kk_fits(token[: -len(suf)], suf)
            ):
                token = token[: -len(suf)]
                break
        else:
            break
    return token


def stem(token: str, lang: Language | None = None) -> str:
    """Suffix-strip one lowercase token.

    Script decides the rules (Latin -> en, Kazakh letters -> kk); ``lang`` only picks
    kk vs ru rules for plain-Cyrillic tokens, so documents and queries stem alike.
    """
    if token.isdigit() or len(token) <= _MIN_STEM:
        return token
    if _is_latin(token):
        return _stem_en(token)
    if lang is Language.KK or any(ch in _KK_LOWER for ch in token):
        return _stem_kk(token)
    return _strip_once(token, _RU_SUFFIXES, _MIN_STEM)


def tokenize(text: str, lang: Language | None = None) -> list[str]:
    """Normalised, stop-word-free, stemmed tokens.

    ``lang=None`` removes the union of all stop-word lists (mixed-language queries).
    """
    stop = _ALL_STOP_WORDS if lang is None else STOP_WORDS[lang] | STOP_WORDS[Language.EN]
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(normalize(text)):
        # 1-letter leftovers ("what's" -> "s") are noise; digits like "5" are facts
        if raw in stop or (len(raw) == 1 and not raw.isdigit()):
            continue
        tokens.append(stem(raw, lang))
    return tokens
