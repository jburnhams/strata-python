"""Reading what was typed into a `value_entry` field: the whole field is one value or it is nothing.

Nothing here searches inside an answer, so "15 8" is not 15.8 and "1 1/3" is not 1/3. Arithmetic is `Fraction`."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Literal, cast

__all__ = [
    "MAX_TEXT",
    "PLACES",
    "SMALL",
    "TENS",
    "UNITS",
    "Bad",
    "Number",
    "Quantity",
    "decimal_text",
    "parse_boxes",
    "parse_expression",
    "parse_number",
    "parse_number_words",
    "parse_quantity",
    "parse_step",
    "tidy",
    "unit_name",
]

MAX_TEXT = 100  # long enough for any answer; short enough that no typed number is expensive to work with
Style = Literal["decimal", "fraction", "mixed", "words", "percent"]


class Bad(Exception):
    """The field cannot be marked as asked; `reason` is the verdict reason."""

    def __init__(self, reason: str = "not_a_value") -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Number:
    """A value and how it was written, which `form` and "not the printed one" depend on."""

    value: Fraction
    style: Style
    whole: int | None = None
    num: int | None = None
    den: int | None = None

    def written(self) -> tuple[object, ...]:
        """Equal for two ways of typing that look the same (1.3 and 1.30), not for equal values (1/2 and 2/4)."""
        parts = (self.whole, self.num, self.den) if self.style in ("fraction", "mixed") else (self.value,)
        return (self.style, *parts)


@dataclass(frozen=True)
class Quantity:
    """`value` is in the dimension's smallest unit."""

    value: Fraction
    dimension: str
    written: tuple[object, ...]
    numbers: tuple[Number, ...] = ()


# Each unit's size in the dimension's smallest one, and the ways it may be spelled.
_SPELT: dict[str, dict[str, tuple[int, str]]] = {
    "length": {
        "mm": (1, "millimetres?|millimeters?"),
        "cm": (10, "centimetres?|centimeters?"),
        "m": (1000, "metres?|meters?"),
        "km": (1_000_000, "kilometres?|kilometers?|kms?"),
    },
    "mass": {"g": (1, "grams?|grammes?"), "kg": (1000, "kilograms?|kilogrammes?|kilos?|kgs")},
    "capacity": {
        "ml": (1, "millilitres?|milliliters?"),
        "cl": (10, "centilitres?|centiliters?"),
        "l": (1000, "litres?|liters?"),
    },
    "money": {"p": (1, "pence|penny"), "£": (100, "pounds?")},
    "time": {
        "s": (1, "seconds?|secs?"),
        "min": (60, "minutes?|mins"),
        "h": (3600, "hours?|hrs?"),
        "day": (86_400, "days?"),
        "week": (604_800, "weeks?"),
    },
    "area": {
        "mm²": (1, "mm2|sq mm|square millimetres?"),
        "cm²": (100, "cm2|sq cm|square centimetres?"),
        "m²": (1_000_000, "m2|sq m|square metres?"),
        "km²": (1_000_000_000_000, "km2|sq km|square kilometres?"),
    },
}
UNITS: dict[str, dict[str, int]] = {d: {u: size for u, (size, _) in units.items()} for d, units in _SPELT.items()}
_NAMES: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (dimension, unit, re.compile(f"{re.escape(unit)}|{spelt}", re.IGNORECASE))
    for dimension, units in _SPELT.items()
    for unit, (_, spelt) in units.items()
)
_UNIT = re.compile(
    # Longest first, so "square metres" is not read as "metres" and "mm" not as "m".
    r"(?<![A-Za-z])(?:"
    + "|".join(
        sorted(
            (a for units in _SPELT.values() for u, (_, s) in units.items() for a in (re.escape(u), *s.split("|"))),
            key=len,
            reverse=True,
        )
    )
    + r")(?![A-Za-z0-9²])",
    re.IGNORECASE,
)

SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_PARTS = {
    "half": 2,
    "halve": 2,
    "third": 3,
    "quarter": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "twentieth": 20,
    "hundredth": 100,
    "thousandth": 1000,
}

_DECIMAL = r"(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_PLAIN = re.compile(rf"(-?) ?({_DECIMAL})")
_FRACTION = re.compile(r"(-?)(?:([0-9]+) )?([0-9]+) ?/ ?([0-9]+)")


def tidy(text: object) -> str:
    """Typed text with one kind of minus and single spaces at the ends; `Bad` if it is not short text."""
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise Bad
    return text.replace("−", "-").replace("–", "-").replace(" ", " ").replace(" ", " ").strip()  # noqa: RUF001


def decimal_text(value: Fraction) -> str | None:
    """`value` as a decimal, or None if it does not end."""
    den, places = value.denominator, 0
    for prime in (2, 5):
        count = 0
        while den % prime == 0:
            den, count = den // prime, count + 1
        places = max(places, count)
    if den != 1:
        return None
    digits = str(abs(value.numerator) * 10**places // value.denominator).rjust(places + 1, "0")
    text = f"{digits[:-places]}.{digits[-places:]}" if places else digits
    return f"-{text}" if value < 0 else text


def _fraction(sign: str, whole: str | None, num: str, den: str) -> Number:
    if int(den) == 0:
        raise Bad
    w = None if whole is None else int(whole)
    value = Fraction(int(num), int(den)) + (w or 0)
    return Number(-value if sign else value, "fraction" if w is None else "mixed", w, int(num), int(den))


def _word_int(word: str) -> int | None:
    if re.fullmatch("[0-9]+", word):
        return int(word)
    return SMALL.index(word) if word in SMALL else None


def _fraction_words(text: str, tails: tuple[str, ...]) -> Number:
    """`[whole] [and] (a|one|n) (half|...)(s) [of a unit]`, or "n out of m"."""
    said = " ".join(text.lower().split())
    out_of = re.fullmatch(r"(\w+) out of (\w+)", said)
    if out_of:
        n, m = _word_int(out_of[1]), _word_int(out_of[2])
        if n is None or not m:
            raise Bad
        return Number(Fraction(n, m), "words")
    for tail in ("of a unit", *tails):
        if said.endswith(f" {tail.lower()}"):
            said = said[: -len(tail) - 1]
            break
    words = said.split(" ")
    part = re.fullmatch("(" + "|".join(_PARTS) + ")(s?)", words.pop())
    if part is None:
        raise Bad
    count = 1
    if words:
        head = words.pop()
        given = 1 if head == "a" else _word_int(head)
        if given is None:
            raise Bad
        count = given
    # "halves" is the only plural of a half; every other part takes "s".
    plural = part[1] == "halve" or bool(part[2])
    if (count == 1) == plural or (part[1] == "half" and count != 1) or (part[1] == "halve" and not part[2]):
        raise Bad
    whole = 0
    if words:
        if words[-1] == "and":
            words.pop()
        given = _word_int(words.pop()) if words else None
        if given is None or words:
            raise Bad
        whole = given
    return Number(whole + Fraction(count, _PARTS[part[1]]), "words")


def parse_number(text: object, *, words: bool = False, tails: tuple[str, ...] = ()) -> Number:
    """A decimal ("10 900", "-0.5"), "a/b", "w a/b", "n%", or with `words` a fraction said in words."""
    said = tidy(text)
    if said.endswith("%"):
        inner = _PLAIN.fullmatch(said[:-1].rstrip())
        if inner is None:
            raise Bad
        value = Fraction(inner[2].replace(" ", "")) / 100
        return Number(-value if inner[1] else value, "percent")
    plain = _PLAIN.fullmatch(said)
    if plain:
        value = Fraction(plain[2].replace(" ", ""))
        return Number(-value if plain[1] else value, "decimal")
    found = _FRACTION.fullmatch(said)
    if found:
        return _fraction(found[1], found[2], found[3], found[4])
    if words:
        return _fraction_words(said, tails)
    raise Bad


def parse_boxes(entry: Mapping[str, object]) -> Number:
    """The stacked boxes `{whole, num, den}`; an unused box is null or empty."""
    boxes: list[str] = []
    for name in ("whole", "num", "den"):
        raw = entry.get(name)
        boxes.append("" if raw is None else tidy(raw))
    whole, num, den = boxes
    if not num and not den:
        if not re.fullmatch("-?[0-9]+", whole):
            raise Bad
        return Number(Fraction(int(whole)), "decimal")
    sign = ""
    if whole.startswith("-"):
        sign, whole = "-", whole[1:]
    elif num.startswith("-") and not whole:
        sign, num = "-", num[1:]
    if not all(re.fullmatch("[0-9]+", box) for box in (num, den)) or (whole and not re.fullmatch("[0-9]+", whole)):
        raise Bad
    return _fraction(sign, whole or None, num, den)


def unit_name(text: object) -> tuple[str, str]:
    """`(dimension, unit)` for a unit written short or spelled out."""
    said = " ".join(tidy(text).split())
    for dimension, unit, pattern in _NAMES:
        if pattern.fullmatch(said):
            return dimension, unit
    raise Bad


def parse_quantity(text: object, *, words: bool = False, tails: tuple[str, ...] = ()) -> Quantity:
    """Numbers each with a unit, larger units first ("1 m 5 cm", "£4 52p", "half a metre")."""
    said = tidy(text)
    pounds = re.fullmatch(rf"(-?) ?£ ?({_DECIMAL})(?:(?: and)? ([0-9]+) ?(?:p|pence))?", said, re.IGNORECASE)
    pieces: list[tuple[Number, str, str]] = []
    if pounds:
        pieces.append((parse_number(pounds[1] + pounds[2]), "money", "£"))
        if pounds[3]:
            pieces.append((parse_number(pounds[1] + pounds[3]), "money", "p"))
    else:
        start = 0
        for found in _UNIT.finditer(said):
            phrase = said[start : found.start()].strip()
            if start:
                phrase = phrase.removeprefix("and ")
            if words:
                phrase = re.sub(r"(?:^| )(?:of )?(?:a|an)$", "", phrase)
                if not phrase:
                    raise Bad
            number = parse_number(phrase, words=words, tails=tails)
            if pieces and said.startswith("-") and not phrase.startswith("-"):
                number = replace(number, value=-number.value)
            pieces.append((number, *unit_name(found[0])))
            start = found.end()
        if not pieces:
            parse_number(said, words=words, tails=tails)  # a bare number is a different fault from nonsense
            raise Bad("missing_unit")
        if said[start:].strip():
            raise Bad
    dimension = pieces[0][1]
    if any(d != dimension for _, d, _ in pieces):
        raise Bad("wrong_unit")
    sizes = [UNITS[dimension][unit] for _, _, unit in pieces]
    if sizes != sorted(set(sizes), reverse=True):
        raise Bad
    total = sum((n.value * size for (n, _, _), size in zip(pieces, sizes, strict=True)), Fraction(0))
    written = tuple((*n.written(), unit) for n, _, unit in pieces)
    return Quantity(total, dimension, written, tuple(n for n, _, _ in pieces))


def parse_number_words(text: object) -> int:
    """A whole number below a million said in English ("nine hundred and fifty one")."""
    words = tidy(text).lower().replace("-", " ").split()
    if words == ["zero"]:
        return 0

    def below_hundred() -> int | None:
        if words and words[0] in TENS:
            total = 20 + 10 * TENS.index(words.pop(0))
            if words and words[0] in SMALL[1:10]:
                total += SMALL.index(words.pop(0))
            return total
        return SMALL.index(words.pop(0)) if words and words[0] in SMALL[1:] else None

    def rest(group: Callable[[], int | None]) -> int:
        """What may follow "hundred" or "thousand": nothing, or ["and"] and more."""
        joined = bool(words) and words[0] == "and"
        if joined:
            words.pop(0)
        found = group()
        if found is None and joined:
            raise Bad
        return found or 0

    def below_thousand() -> int | None:
        if len(words) > 1 and words[1] == "hundred" and words[0] in ["a", *SMALL[1:10]]:
            head = words.pop(0)
            words.pop(0)
            return 100 * (1 if head == "a" else SMALL.index(head)) + rest(below_hundred)
        return below_hundred()

    if words[:2] == ["a", "thousand"]:
        words[0] = "one"
    total = below_thousand()
    if total is None:
        raise Bad
    if words and words[0] == "thousand" and total:
        words.pop(0)
        total = total * 1000 + rest(below_thousand)
    if words:
        raise Bad
    return total


def parse_step(text: object) -> tuple[str, Number]:
    """An operator and a number ("+0.2", "x 3")."""
    said = tidy(text)
    found = re.fullmatch(r"([+\-×÷x*/]) ?(.+)", said)  # noqa: RUF001
    if found is None:
        parse_number(said)  # the number without its sign
        raise Bad("wrong_form")
    op = {"x": "×", "*": "×", "/": "÷"}.get(found[1], found[1])  # noqa: RUF001
    number = parse_number(found[2])
    if number.value < 0:
        raise Bad
    return op, number


PLACES = {"Th": 1000, "H": 100, "T": 10, "U": 1, "t": Fraction(1, 10), "h": Fraction(1, 100)}
_TOKEN = re.compile(rf" *(?:({_DECIMAL})(?: ?(Th|[HTUth])(?![A-Za-z]))?|([+\-×x*]))")  # noqa: RUF001


def parse_expression(text: object) -> tuple[Fraction, frozenset[str]]:
    """The value of a sum, product or place-value form, and which of those it uses."""
    said = tidy(text)
    at = 0
    terms: list[Fraction] = []
    forms: set[str] = set()
    sign, joiner, placed = 1, "+", False
    while at < len(said):
        found = _TOKEN.match(said, at)
        if found is None:
            raise Bad
        at = found.end()
        digits, place, op = found[1], found[2], found[3]
        if op:
            if joiner or not terms:
                raise Bad
            joiner = op
            if op in "+-":
                sign, placed = (1 if op == "+" else -1), False
                forms.add("sum")
            else:
                forms.add("product")
            continue
        value = Fraction(digits.replace(" ", "")) * (PLACES[place] if place else 1)
        if place:
            forms.add("place_value")
        if not joiner:
            # "9 H 2 T" adds its places with no sign; two bare numbers side by side are not a sum.
            if not (place and placed):
                raise Bad
            terms.append(sign * value)
        elif joiner in "+-":
            terms.append(sign * value)
        else:
            terms[-1] *= value
        joiner, placed = "", bool(place)
    if joiner or not terms:
        raise Bad
    return sum(terms, Fraction(0)), frozenset(forms)


def mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise Bad
    return cast("Mapping[str, object]", value)
