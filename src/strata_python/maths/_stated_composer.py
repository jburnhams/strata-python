# ruff: noqa: RUF001, RUF003
"""Sheets whose right lines can be listed (MEP equation-composer), played by `equation_from_picture`'s `stated` param:
card sentences, comparisons of stated amounts and letters, corrections of a false line, routes read in order.

The author writes each accepted line as its tiles, so decimals, units, signed numbers and letters need no parser.
Nothing is worked out unless a line asks for truth (`truth`), which reads whole numbers only."""

from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.equations import parse_statement
from strata_python.exercises import Verdict
from strata_python.maths._picture_family import as_list, as_map

__all__ = ["StatedParams", "check_stated", "example_stated", "stated_feedback", "stated_stimulus"]

_MAX_TOKENS = 61
_NUMBERISH = re.compile(r"[0-9.]+")
_MIRROR = {"=": "=", "≠": "≠", "≈": "≈", "<": ">", ">": "<", "≤": "≥", "≥": "≤"}
MESSAGES = {
    "invalid_value": "Make a number sentence with the tiles",
    "false_equation": "Is that true?",
    "true_equation": "This line is for one that is not true",
    "not_in_picture": "Look at the question again",
    "repeat": "Find a different one",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


Tokens = tuple[str, ...]


class StatedSlot(_Frozen):
    prefix: Tokens = Field(default=(), max_length=12)  # printed before the line
    suffix: Tokens = Field(default=(), max_length=12)  # printed after it
    accept: tuple[Tokens, ...] = Field(default=(), max_length=40)  # this line only; otherwise the sheet's
    truth: bool | None = None  # any true (or untrue) statement of whole numbers, instead of a list
    original: Tokens = Field(default=(), max_length=25)  # with `truth`: the printed line to correct
    edits: int = Field(default=1, ge=1, le=3)  # tiles of `original` that may change


class StatedParams(_Frozen):
    slots: tuple[StatedSlot, ...] = Field(min_length=1, max_length=20)
    accept: tuple[Tokens, ...] = Field(default=(), max_length=60)  # lines any slot without its own may hold
    require: int | None = Field(default=None, ge=1, le=20)
    mirror: bool = True  # "2>1" says "1<2", and is the same line
    tiles: Tokens = Field(default=(), max_length=60)  # extra to the digits and + − = < >
    scene: dict[str, Any] | None = None
    text: str | None = Field(default=None, max_length=600)
    instruction: str = Field(default="Write the number sentences.", max_length=300)

    @model_validator(mode="after")
    def _check(self) -> StatedParams:
        for slot in self.slots:
            if slot.truth is None and not (slot.accept or self.accept):
                raise ValueError("a line needs what it accepts, or a truth")
            if slot.original and slot.truth is not True:
                raise ValueError("a correction is a true line")
        if any(not line or len(line) > _MAX_TOKENS for s in self.slots for line in (*s.accept, *self.accept)):
            raise ValueError("an accepted line has 1 to 61 tiles")
        if not check_stated(self, example_stated(self)).correct:
            raise ValueError("no response meets the requirement")
        return self


def _words(tokens: Sequence[str]) -> list[str]:
    """Tiles with typed digits joined into numbers and the hyphen read as the minus sign."""
    out: list[str] = []
    for token in ("−" if t == "-" else t for t in tokens):
        if out and _NUMBERISH.fullmatch(token) and _NUMBERISH.fullmatch(out[-1]):
            out[-1] += token
        else:
            out.append(token)
    return out


def _key(p: StatedParams, tokens: Sequence[str]) -> str:
    """One spelling for a line and, where `mirror`, the line read from the other end."""
    words = _words(tokens)
    spelt = " ".join(words)
    if not p.mirror:
        return spelt
    sides: list[list[str]] = [[]]
    signs: list[str] = []
    for word in words:
        if word in _MIRROR:
            signs.append(word)
            sides.append([])
        else:
            sides[-1].append(word)
    back = " ".join(sides[-1])
    for sign, side in zip(reversed(signs), reversed(sides[:-1]), strict=True):
        back += " " + " ".join([_MIRROR[sign], *side])
    return min(spelt, " ".join(back.split()))


def _whole(slot: StatedSlot) -> int:
    return len(slot.prefix) + len(slot.suffix)


def _judge_line(p: StatedParams, slot: StatedSlot, tokens: list[str]) -> tuple[str | None, str]:
    """(fault, identity) of one filled line, its printed tiles included."""
    line = _words([*slot.prefix, *tokens, *slot.suffix])
    key = _key(p, line)
    if slot.truth is None:
        accepted = {_key(p, _words([*slot.prefix, *a, *slot.suffix])) for a in slot.accept or p.accept}
        return (None if key in accepted else "not_in_picture"), key
    statement = parse_statement(line)
    if statement is None or not statement.relations:
        return "invalid_value", key
    if statement.true is not slot.truth:
        return ("false_equation" if slot.truth else "true_equation"), key
    if slot.original:
        before = _words(slot.original)
        changed = sum(a != b for a, b in zip(before, line, strict=False)) + abs(len(before) - len(line))
        if not 1 <= changed <= slot.edits:
            return "not_in_picture", key
    return None, key


def _need(p: StatedParams) -> int:
    if p.require is not None:
        return min(p.require, len(p.slots))
    own = sum(bool(s.accept) or s.truth is not None for s in p.slots)
    spare = len({_key(p, a) for a in p.accept})
    return min(own + spare, len(p.slots))


def _judge(p: StatedParams, response: object) -> list[str | None] | None:
    """Per slot: None (empty), "" (good) or a fault. None: not a response."""
    answer = as_map(response)
    raw = None if answer is None else as_list(answer.get("sentences"), len(p.slots))
    if raw is None:
        return None
    out: list[str | None] = [None] * len(p.slots)
    seen: set[str] = set()
    for i, item in enumerate(raw):
        tokens = as_list(item, _MAX_TOKENS)
        if tokens is None or not all(isinstance(t, str) and len(t) <= 12 for t in tokens):
            out[i] = "invalid_value"
            continue
        if not tokens:
            continue
        fault, key = _judge_line(p, p.slots[i], cast("list[str]", tokens))
        if fault is None and key in seen:
            fault = "repeat"
        seen.add(key)
        out[i] = fault or ""
    return out


def check_stated(p: StatedParams, response: object) -> Verdict:
    """Judge an untrusted response; never raises."""
    faults = _judge(p, response)
    if faults is None:
        return Verdict(False, 0.0, "invalid_value")
    need = max(_need(p), 1)
    good = faults.count("")
    wrong = [f for f in faults if f]
    if not wrong and good >= need:
        return Verdict(True, 1.0)
    score = min(good, need - 1) / need
    return Verdict(False, score, wrong[0] if wrong else "incomplete")


def stated_feedback(p: StatedParams, response: object) -> list[tuple[Literal["correct", "wrong"] | None, str]]:
    faults = _judge(p, response)
    if faults is None:
        return [(None, "")] * len(p.slots)
    return [(None, "") if f is None else ("correct", "") if f == "" else ("wrong", MESSAGES[f]) for f in faults]


def _candidates(p: StatedParams, slot: StatedSlot) -> list[list[str]]:
    if slot.truth is None:
        return [list(a) for a in slot.accept or p.accept]
    if slot.original:
        before = _words(slot.original)
        numbers = [str(n) for n in range(201)]
        out: list[list[str]] = []
        for at in range(len(before)):
            swaps = numbers if before[at].isdigit() else ["+", "−", "=", "<", ">"]
            out += [[*before[:at], new, *before[at + 1 :]] for new in swaps]
    else:
        out = [[str(a), r, str(b)] for a, b, r in itertools.product(range(12), range(12), ("=", "<", ">", "≠"))]
    trimmed = out if not _whole(slot) else [t[len(slot.prefix) : len(t) - len(slot.suffix)] for t in out]
    return trimmed


def example_stated(p: StatedParams) -> dict[str, Any]:
    """A response that passes: the fussiest lines first."""
    lines: list[list[str]] = [[] for _ in p.slots]
    used: set[str] = set()
    got = 0
    order = sorted(range(len(p.slots)), key=lambda i: not (p.slots[i].accept or p.slots[i].truth is not None))
    for i in order:
        if got >= _need(p):
            break
        for tokens in _candidates(p, p.slots[i]):
            fault, key = _judge_line(p, p.slots[i], tokens)
            if fault is None and key not in used:
                used.add(key)
                lines[i] = tokens
                got += 1
                break
    return {"sentences": lines}


def stated_stimulus(p: StatedParams) -> dict[str, Any]:
    """What the board draws: the printed tiles and the tile set, never an accepted line."""
    tiles = [*(str(n) for n in range(10)), "+", "−", "=", "<", ">", *p.tiles]
    out: dict[str, Any] = {
        "kind": "equation_from_picture",
        "mode": "stated",
        "instruction": p.instruction,
        "tiles": list(dict.fromkeys(tiles)),
        "slots": [{"prefix": list(s.prefix), "suffix": list(s.suffix)} for s in p.slots],
    }
    if p.scene is not None:
        out["scene"] = p.scene
    if p.text:
        out["text"] = p.text
    return out
