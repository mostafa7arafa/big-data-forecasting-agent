"""Find quantities written in words, which the verifier can't trace.

Quantities are written in digits. A spelled-out one is always a problem; it is
never parsed, so a misread can't pass as another number. A ratio word such as
"doubled" needs a number in digits beside it, which is then traced as usual.
"""

import re

from analyst.verify.numbers import extract_numbers

SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
#: ends the clause a denial or a question word reaches over.
CLAUSE_BREAK = re.compile(
    r"""[,;:.()/\u2013\u2014\u2026"'`\u2018\u2019\u201c\u201d]|(?<!\w)-|-(?!\w)"""
    r"|\b(?:but|and|because|since|so|yet|although|though|however|while|whereas"
    r"|when|as|given|thus|until|that|which|who)\b",
    re.IGNORECASE,
)

_SEP = r"[\s\u2010\u2011-]+"
_COUNT = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen"
    r"|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty"
    r"|fifty|sixty|seventy|eighty|ninety)"
)
_SCALE = r"(?:hundred|thousand|million|billion)"
_JOIN = r"(?:and|point|an?|half)"
# "times" is lower case only ("Times" is a name) and compares something: not
# "ran three times" or "three times a day".
_UNIT = r"(?:percentage\s+points?|percent|per\s+cent|pct|(?-i:times)(?=\s+(?!(?:an?|per|in|on|over)\b)\w))"
_IN_WORDS = re.compile(
    rf"\b(?:{_COUNT}|hundred|half|an?(?={_SEP}{_SCALE}\b))\b"
    rf"(?:{_SEP}(?:{_COUNT}|{_SCALE}|{_JOIN})\b)*(?P<unit>{_SEP}{_UNIT}\b)?",
    re.IGNORECASE,
)
_HAS_SCALE = re.compile(rf"{_SEP}{_SCALE}\b", re.IGNORECASE)
_TRAILING_JOIN = re.compile(rf"(?:{_SEP}{_JOIN})+$", re.IGNORECASE)
_BARE_HUNDRED = re.compile(rf"(?:one|an?){_SEP}hundred", re.IGNORECASE)

_RATIO = re.compile(
    r"\b(?:doubled|tripled|quadrupled|halved|doubles|triples"
    r"|doubling|tripling|halving|more\s+than\s+twice"
    r"|twice\s+(?:as|the|that|what|(?-i:[A-Z])\w*)"
    rf"|(?:{_COUNT}|hundred)[\u2010\u2011-]?fold"
    r"|(?:to|will|would|did|could|may|might|can)\s+(?:(?:more\s+than|nearly|almost|roughly|about)\s+)?"
    r"(?:double|triple|halve))\b"
    rf"(?!{_SEP}(?:check|count|confirm))",
    re.IGNORECASE,
)
# "doubled vs. 2024 (100 to 204)" and a list under "doubled:" are one sentence.
_ABBREVIATION = re.compile(r"\b(vs|i\.e|e\.g|approx)\.(?=\s)", re.IGNORECASE)
_LIST_AFTER_COLON = re.compile(r":[ \t]*\n+(?:[ \t]*(?:[-*\u2022]|\d+[.)])[ \t].*(?:\n|$))+")
_DENIED = re.compile(
    r"\b(?:(?<!with )(?<!without )(?<!in )(?<!for )no(?!\s+(?:doubt|less))"
    r"|not(?!\s+(?:only|just|merely|simply|surprisingly|in)\b)|cannot"
    r"|never|neither|hardly|whether|if)\b",
    re.IGNORECASE,
)


def _quantities(text: str) -> list[str]:
    """Quantities in words: "one hundred and twelve percent", "half a million"."""
    found = []
    for m in _IN_WORDS.finditer(text):
        phrase = m.group(0)
        if not m.group("unit"):
            phrase = _TRAILING_JOIN.sub("", phrase)
            if not _HAS_SCALE.search(phrase):
                continue  # "two", "half a"
            after = text[m.start() + len(phrase) :]
            if _BARE_HUNDRED.fullmatch(phrase) and not re.match(r"\s+\w", after):
                continue  # "a scale up to one hundred"
        found.append(" ".join(phrase.split()))
    return found


def _denied(before: str) -> bool:
    """Whether the clause that ends ``before`` denies or questions what follows."""
    before = re.sub(r"n['\u2019]t\b", " not", before)
    before = re.sub(r"(?<=\w)['\u2019](?=\w)", "", before)
    return _DENIED.search(CLAUSE_BREAK.split(before)[-1]) is not None


def _sentences(text: str) -> list[str]:
    text = _ABBREVIATION.sub(r"\1", text)
    text = _LIST_AFTER_COLON.sub(lambda m: " ".join(m.group(0).split()) + "\n", text)
    return SENTENCE_END.split(text)


def wording_problems(text: str, *, exclude: str = "") -> list[str]:
    """Problems with quantities in words, and ratio words with no number beside them.

    ``exclude`` is the question, as for :func:`extract_numbers`: a rank or count
    it exempts is not a number the sentence rests on.
    """
    problems = [
        f'quantity in words "{phrase}": write it in digits' for phrase in _quantities(text)
    ]
    for sentence in _sentences(text):
        if extract_numbers(sentence, exclude=exclude):
            continue
        problems += [
            f'"{m.group(0)}" without its numbers: state them in digits'
            for m in _RATIO.finditer(sentence)
            if not _denied(sentence[: m.start()])
        ]
    return problems
