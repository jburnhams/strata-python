"""`strata.maths.word_problem_story@1`: short read-aloud number stories (MEP spec `word-problem-story`).

Join, take away, missing part, several steps, sharing under rules, choosing the equation and counting a modelled
process. Every number is small (0 to 30) and every step is marked on its own; a step that follows rightly from the
pupil's own wrong earlier answer is `follow_through`, not right. All wording is our own.

Decisions where the spec leaves room:
- An unknown that can be read two ways ("9 − eaten = left") is a step with `either_unknown`.
- `also_accept` gives extra right answers for a step (the dog that may or may not be counted).
- `choices` take the single true equation as right unless `answer` names one.
- `count_model` with just an `answer` and no steps is one asked step `s1`."""

# ruff: noqa: RUF001, RUF002
# The minus sign is what a story and its sentences show.

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.equations import parse
from strata_python.exercises import Verdict
from strata_python.maths._common import format_text, is_strict_int, parse_int_list
from strata_python.maths._picture_family import literal
from strata_python.templates.model import (
    BuiltRound,
    EmptyModel,
    SampleResponses,
    Step,
    TrapResponse,
    VerificationContext,
    Wording,
)
from strata_python.templates.pool import PooledParams, drawn

__all__ = [
    "StoryGeneratorParams",
    "StoryParams",
    "WordProblemStoryGenerator",
    "accepts",
    "act_out",
    "check_story",
    "count_words",
    "example",
    "step_values",
]

Kind = Literal["join", "take", "missing", "steps", "split", "equation_choice", "count_model"]
MINUS = "−"
MAX_VALUE = 30
_WORDS = (
    "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
)  # fmt: skip


def count_words(n: int, noun: str, plural: str | None = None) -> str:
    """ "no apples", "one apple", "two apples": number words up to twenty, numerals after."""
    word = _WORDS[n] if 0 <= n < len(_WORDS) else str(n)
    return f"{word} {noun if n == 1 else (plural or noun + 's')}"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoryStep(_Frozen):
    id: str = Field(pattern=r"^[a-z0-9_]{1,20}$")
    op: Literal["+", "-", "−"]
    args: tuple[str | int, ...] = Field(min_length=2, max_length=4)
    ask: bool = True
    form: Literal["answer", "sentence"] = "answer"
    either_unknown: bool = False
    also_accept: tuple[int, ...] = ()
    # Which sentence of the story tells this step's change, for acting it out. Left out, the one after the start.
    sentence: int | None = Field(default=None, ge=0, le=4)

    @property
    def sign(self) -> str:
        return "+" if self.op == "+" else MINUS


class Split(_Frozen):
    total: int = Field(ge=0, le=MAX_VALUE)
    fields: tuple[str, ...] = Field(min_length=2, max_length=4)
    rules: tuple[str, ...] = Field(default=(), max_length=4)
    columns: int = Field(default=1, ge=1, le=4)


class SceneGroup(_Frozen):
    kind: str = Field(min_length=1, max_length=20)
    count: int = Field(ge=0, le=20)


class StoryParams(_Frozen):
    kind: Kind
    text: tuple[str, ...] = Field(min_length=1, max_length=5)
    quantities: dict[str, int] = Field(default_factory=dict[str, int], max_length=8)
    steps: tuple[StoryStep, ...] = Field(default=(), max_length=4)
    unit: str = Field(default="", max_length=30)
    split: Split | None = None
    choices: tuple[str, ...] = Field(default=(), max_length=4)
    answer: int | None = Field(default=None, ge=0, le=MAX_VALUE)
    scene: tuple[SceneGroup, ...] = Field(default=(), max_length=4)
    follow_up: bool = False
    counters: bool = True
    """Whether the tray of counters is offered; a step that takes the aids away says no."""
    accept_forms: tuple[str, ...] = Field(default=(), max_length=4)
    level: Literal["reception", "y1"] = "y1"
    instruction: str = Field(default="Listen to the story, then answer.", max_length=200)

    @model_validator(mode="after")
    def _check(self) -> StoryParams:
        if any(not 0 < len(s) <= 120 for s in self.text):
            raise ValueError("each sentence has 1 to 120 characters")
        if any(not 0 <= v <= MAX_VALUE for v in self.quantities.values()):
            raise ValueError("quantities are 0 to 30")
        if any(s.sentence is not None and s.sentence >= len(self.text) for s in self.steps):
            raise ValueError("a step's sentence is one of the story's")
        if self.kind == "split":
            self._check_split()
        elif self.kind == "equation_choice":
            self._check_choices()
        elif self.kind == "count_model" and not self.steps:
            if self.answer is None:
                raise ValueError("count_model needs steps or an answer")
        else:
            self._check_steps()
        return self

    def _check_steps(self) -> None:
        if not self.steps or not any(s.ask for s in self.steps):
            raise ValueError("needs at least one asked step")
        if len({s.id for s in self.steps}) != len(self.steps) or {s.id for s in self.steps} & set(self.quantities):
            raise ValueError("step ids must be new and unique")
        high = 10 if self.level == "reception" else MAX_VALUE
        known = dict(self.quantities)
        for step in self.steps:
            if any(isinstance(a, str) and a not in known for a in step.args):
                raise ValueError(f"{step.id} uses an id that is not known yet")
            if any(isinstance(a, int) and not 0 <= a <= MAX_VALUE for a in step.args):
                raise ValueError(f"{step.id} has a number outside 0 to {MAX_VALUE}")
            value = _apply(step.op, [known[a] if isinstance(a, str) else a for a in step.args])
            if not 0 <= value <= high:
                raise ValueError(f"{step.id} is outside 0 to {high}")
            known[step.id] = value

    def _check_split(self) -> None:
        if self.split is None:
            raise ValueError("split needs a split")
        if len(set(self.split.fields)) != len(self.split.fields):
            raise ValueError("fields must be different")
        for rule in self.split.rules:
            _rule(rule, self.split.fields)
        if len(_split_columns(self.split, self.split.columns)) < self.split.columns:
            raise ValueError("there are not enough different answers")

    def _check_choices(self) -> None:
        if len(self.choices) < 2:
            raise ValueError("needs 2 to 4 choices")
        parsed = [_parse_choice(c) for c in self.choices]
        if any(s is None for s in parsed):
            raise ValueError("choices are number sentences")
        true = [i for i, s in enumerate(parsed) if s is not None and s.true]
        if self.answer is None and len(true) != 1:
            raise ValueError("exactly one choice must be true, or name the answer")
        if self.answer is not None and self.answer >= len(self.choices):
            raise ValueError("answer must name a choice")

    @property
    def implied_steps(self) -> tuple[StoryStep, ...]:
        if self.kind == "count_model" and not self.steps:
            return (StoryStep(id="s1", op="+", args=(cast("int", self.answer), 0)),)
        return self.steps


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d+|[+=−-]", text)


def _parse_choice(text: str) -> Any:
    return parse(_tokens(text)) if re.fullmatch(r"[\d\s+=−-]{1,40}", text) else None


# ---------------------------------------------------------------- split rules


def _rule(text: str, fields: Sequence[str]) -> list[tuple[int, str | None]]:
    """A linear equality as terms that must add to zero: (coefficient, field or None for a plain number)."""
    sides = text.split("=")
    if len(sides) != 2 or len(text) > 80:
        raise ValueError(f"not a rule: {text}")
    terms: list[tuple[int, str | None]] = []
    for side, flip in zip(sides, (1, -1), strict=True):
        compact = side.replace(MINUS, "-").replace(" ", "")
        found = re.findall(r"([+-]?)(?:(\d+)\*)?([a-z_]+|\d+)", compact)
        if not found or "".join(s + (f"{c}*" if c else "") + t for s, c, t in found) != compact:
            raise ValueError(f"not a rule: {text}")
        for sign, coefficient, term in found:
            factor = flip * (-1 if sign == "-" else 1) * int(coefficient or 1)
            if term.isdigit():
                terms.append((factor * int(term), None))
            elif term in fields:
                terms.append((factor, term))
            else:
                raise ValueError(f"unknown field {term} in rule")
    return terms


def _holds(split: Split, column: Mapping[str, int]) -> bool:
    if sum(column.values()) != split.total:
        return False
    return all(sum(f * (column[name] if name else 1) for f, name in _rule(r, split.fields)) == 0 for r in split.rules)


def _split_columns(split: Split, limit: int) -> list[dict[str, int]]:
    """Up to `limit` different valid columns (at most four fields of at most 30, so the search is small)."""
    found: list[dict[str, int]] = []
    names = split.fields

    def walk(i: int, left: int, column: dict[str, int]) -> None:
        if len(found) >= limit:
            return
        if i == len(names) - 1:
            column[names[i]] = left
            if _holds(split, column):
                found.append(dict(column))
            return
        for value in range(left + 1):
            column[names[i]] = value
            walk(i + 1, left - value, column)

    walk(0, split.total, {})
    return found


# ---------------------------------------------------------------- judging


def _apply(op: str, values: Sequence[int]) -> int:
    return sum(values) if op == "+" else values[0] - sum(values[1:])


def step_values(p: StoryParams) -> dict[str, int]:
    """The true value of every quantity and step."""
    known = dict(p.quantities)
    for step in p.implied_steps:
        known[step.id] = _apply(step.op, [known[a] if isinstance(a, str) else a for a in step.args])
    return known


def _sentence(raw: object) -> tuple[list[int], str, int] | None:
    if not isinstance(raw, Mapping):
        return None
    data = cast("Mapping[str, object]", raw)
    left = parse_int_list(data.get("left"))
    op, result = data.get("op"), data.get("result")
    if left is None or not 2 <= len(left) <= 6 or op not in ("+", "-", MINUS) or not is_strict_int(result):
        return None
    if any(not 0 <= v <= 1000 for v in (*left, result)):
        return None
    return left, "+" if op == "+" else MINUS, result


def _same_args(sign: str, left: Sequence[int], want: Sequence[int]) -> bool:
    if sign == "+":
        return sorted(left) == sorted(want)
    return list(left) == list(want)


def _matches_step(step: StoryStep, args: Sequence[int], value: int, got: tuple[list[int], str, int]) -> bool:
    left, sign, result = got
    if sign != step.sign:
        return False
    if _same_args(sign, left, args) and (result == value or result in step.also_accept):
        return True
    # "9 - eaten = left" and "9 - left = eaten" say the same thing.
    return step.either_unknown and sign == MINUS and len(args) == 2 and left == [args[0], value] and result == args[1]


def _form_matches(form: str, got: tuple[list[int], str, int]) -> bool:
    wanted = parse(_tokens(form))
    if wanted is None:
        return False
    left, sign, result = got
    side = wanted.left if len(wanted.left.terms) > 1 else wanted.right
    total = wanted.right if side is wanted.left else wanted.left
    signs = {("+" if s == "+" else MINUS) for s in side.signs}
    return signs == {sign} and _same_args(sign, left, side.terms) and result == total.value


Status = Literal["correct", "follow_through", "wrong"]


def _step_statuses(p: StoryParams, given: Mapping[str, object]) -> list[Status] | None:
    values = step_values(p)
    mine = dict(p.quantities)
    out: list[Status] = []
    for step in p.implied_steps:
        args = [values[a] if isinstance(a, str) else a for a in step.args]
        own = [mine.get(a, values[a]) if isinstance(a, str) else a for a in step.args]
        value = values[step.id]
        if not step.ask:
            mine[step.id] = _apply(step.op, own)
            continue
        raw = given.get(step.id)
        result: int | None = None
        right = follows = False
        if raw is not None:
            if not isinstance(raw, Mapping):
                return None
            answer = cast("Mapping[str, object]", raw)
            if step.form == "answer":
                number = answer.get("answer")
                if not is_strict_int(number) or not 0 <= number <= 1000:
                    return None
                result = number
                right = number == value or number in step.also_accept
                follows = own != args and number == _apply(step.op, own)
            else:
                got = _sentence(answer)
                if got is None:
                    return None
                result = got[2]
                right = _matches_step(step, args, value, got)
                follows = own != args and _matches_step(step, own, _apply(step.op, own), got)
        out.append("correct" if right else "follow_through" if follows else "wrong")
        if result is not None:
            mine[step.id] = result
    return out


def _steps_verdict(p: StoryParams, data: Mapping[str, object]) -> Verdict:
    raw = data.get("steps")
    asked = [s for s in p.implied_steps if s.ask]
    if not isinstance(raw, Mapping):
        return Verdict(False, 0.0, "invalid_value")
    # A step sent as null is one not answered yet.
    given = {k: v for k, v in cast("Mapping[str, object]", raw).items() if v is not None}
    if len(cast("Mapping[str, object]", raw)) > len(asked) or set(cast("Mapping[str, object]", raw)) - {
        s.id for s in asked
    }:
        return Verdict(False, 0.0, "invalid_value")
    final = asked[-1]
    if final.form == "sentence" and set(given) == {final.id}:
        got = _sentence(given[final.id])
        if got is not None and any(_form_matches(f, got) for f in p.accept_forms):
            return Verdict(True, 1.0)
    statuses = _step_statuses(p, given)
    if statuses is None:
        return Verdict(False, 0.0, "invalid_value")
    good = statuses.count("correct")
    if good == len(statuses):
        return Verdict(True, 1.0)
    score = good / len(statuses)
    if len(given) < len(asked):
        return Verdict(False, score, "incomplete")
    reason = "wrong_step"
    if "follow_through" in statuses:
        reason = "follow_through"
    elif len(asked) == 1:
        reason = _near_miss(p, asked[0], given)
    return Verdict(False, score, reason)


def _near_miss(p: StoryParams, step: StoryStep, given: Mapping[str, object]) -> str:
    values = step_values(p)
    args = [values[a] if isinstance(a, str) else a for a in step.args]
    raw = cast("Mapping[str, object]", given[step.id])
    number = raw.get("answer" if step.form == "answer" else "result")
    if number == _apply("-" if step.op == "+" else "+", args):
        return "wrong_operation"
    if len(args) > 2 and number == _apply(step.op, args[:-1]):
        return "missed_a_part"
    if is_strict_int(number) and abs(number - values[step.id]) == 1:
        return "off_by_one"
    return "wrong_step"


def _split_verdict(p: StoryParams, data: Mapping[str, object]) -> Verdict:
    split = cast("Split", p.split)
    raw = data.get("columns")
    if not isinstance(raw, (list, tuple)) or len(cast("Sequence[object]", raw)) > 12:
        return Verdict(False, 0.0, "invalid_value")
    seen: set[tuple[int, ...]] = set()
    fault: str | None = None
    for item in cast("Sequence[object]", raw):
        if not isinstance(item, Mapping):
            return Verdict(False, 0.0, "invalid_value")
        column = cast("Mapping[object, object]", item)
        if set(column) != set(split.fields):
            return Verdict(False, 0.0, "invalid_value")
        numbers: dict[str, int] = {}
        for name in split.fields:
            number = column[name]
            if not is_strict_int(number) or not 0 <= number <= 1000:
                return Verdict(False, 0.0, "invalid_value")
            numbers[name] = number
        key = tuple(numbers.values())
        if key in seen:
            fault = fault or "repeat"
        elif sum(key) != split.total:
            fault = fault or "wrong_total"
        elif not _holds(split, numbers):
            fault = fault or "broke_a_rule"
        else:
            seen.add(key)
    score = min(len(seen), split.columns) / split.columns
    if fault:
        return Verdict(False, min(score, (split.columns - 1) / split.columns), fault)
    if len(seen) < split.columns:
        return Verdict(False, score, "incomplete")
    return Verdict(True, 1.0)


def _correct_choice(p: StoryParams) -> int:
    if p.answer is not None:
        return p.answer
    return next(i for i, c in enumerate(p.choices) if _parse_choice(c).true)


def check_story(p: StoryParams, response: object) -> Verdict:
    if not isinstance(response, Mapping):
        return Verdict(False, 0.0, "invalid_value")
    data = cast("Mapping[str, object]", response)
    if p.kind == "split":
        return _split_verdict(p, data)
    if p.kind == "equation_choice":
        choice = data.get("choice")
        if not is_strict_int(choice) or not 0 <= choice < len(p.choices):
            return Verdict(False, 0.0, "invalid_value")
        right = choice == _correct_choice(p)
        return Verdict(True, 1.0) if right else Verdict(False, 0.0, "wrong_equation")
    return _steps_verdict(p, data)


def accepts(p: StoryParams, response: object) -> bool:
    return check_story(p, response).correct


def step_feedback(p: StoryParams, response: object) -> list[Status]:
    """A status for each asked step, in order (empty when the response is not readable)."""
    if not isinstance(response, Mapping):
        return []
    raw = cast("Mapping[str, object]", response).get("steps")
    if not isinstance(raw, Mapping):
        return []
    return _step_statuses(p, cast("Mapping[str, object]", raw)) or []


def act_out(p: StoryParams, response: object) -> dict[str, Any] | None:
    """The story told again with objects, for feedback on a wrong answer: each step's start, what appears or leaves and
    the count after. `replay` is the sentence to hear again when the pupil chose the wrong operation. None when the answer
    is right or there is nothing to act (sharing, choosing a sum).

    It tells the answer, so it is for after marking only; it is never part of the stimulus."""
    if p.kind in ("split", "equation_choice") or check_story(p, response).correct:
        return None
    values = step_values(p)
    given: Mapping[str, object] = {}
    if isinstance(response, Mapping):
        raw = cast("Mapping[str, object]", response).get("steps")
        if isinstance(raw, Mapping):
            given = cast("Mapping[str, object]", raw)
    acts: list[dict[str, Any]] = []
    replay: int | None = None
    for i, step in enumerate(p.implied_steps):
        args = [values[a] if isinstance(a, str) else a for a in step.args]
        sentence = step.sentence if step.sentence is not None else min(i + 1, len(p.text) - 1)
        if p.kind == "missing":
            # The whole is told and one part: count on from the part until the whole is there.
            whole, part = args[0], sum(args[1:])
            acts.append({"sentence": sentence, "start": part, "add": whole - part, "take": 0, "total": whole})
        else:
            add = sum(args[1:]) if step.op == "+" else 0
            take = 0 if step.op == "+" else sum(args[1:])
            acts.append({"sentence": sentence, "start": args[0], "add": add, "take": take, "total": values[step.id]})
        answer = given.get(step.id)
        if replay is None and isinstance(answer, Mapping):
            data = cast("Mapping[str, object]", answer)
            sign = data.get("op")
            number = data.get("answer", data.get("result"))
            other = _apply("-" if step.op == "+" else "+", args)
            if (isinstance(sign, str) and ("+" if sign == "+" else MINUS) != step.sign) or (
                number == other and other != values[step.id]
            ):
                replay = sentence
    return {"unit": p.unit, "acts": acts, "replay": replay}


def example(p: StoryParams) -> dict[str, Any]:
    """One right response."""
    if p.kind == "split":
        split = cast("Split", p.split)
        return {"columns": _split_columns(split, split.columns)}
    if p.kind == "equation_choice":
        return {"choice": _correct_choice(p)}
    values = step_values(p)
    steps: dict[str, Any] = {}
    for step in p.implied_steps:
        if not step.ask:
            continue
        if step.form == "answer":
            steps[step.id] = {"answer": values[step.id]}
        else:
            args = [values[a] if isinstance(a, str) else a for a in step.args]
            steps[step.id] = {"left": args, "op": step.sign, "result": values[step.id]}
    return {"steps": steps}


# ---------------------------------------------------------------- generator


class StoryGeneratorParams(PooledParams, _Frozen):
    kind: Kind | Literal["any"] = "any"
    level: Literal["reception", "y1"] = "reception"
    item: StoryParams | None = None


# (who or what, one of them, several, where they are, how more arrive, how some leave)
_SETTINGS: tuple[tuple[str, str, str, str, str], ...] = (
    ("rabbit", "rabbits", "in the field", "hop in", "hop away"),
    ("shell", "shells", "on the beach", "wash up", "are washed away"),
    ("apple", "apples", "in the bowl", "are added", "are eaten"),
    ("child", "children", "in the park", "arrive", "go home"),
    ("duck", "ducks", "on the pond", "swim up", "fly away"),
    ("book", "books", "on the shelf", "are put back", "are borrowed"),
)


def _sentence_case(text: str) -> str:
    return text[0].upper() + text[1:]


def _there(n: int, one: str, many: str, where: str) -> str:
    return f"There {'is' if n == 1 else 'are'} {count_words(n, one, many)} {where}."


def _verb(n: int, phrase: str) -> str:
    """Agree a plural verb phrase ("hop in", "are eaten") with a count of one."""
    if n != 1:
        return phrase
    first, _, rest = phrase.partition(" ")
    regular = first + ("es" if first.endswith(("sh", "ch")) else "s")
    if first.endswith("y") and first[-2:-1] not in "aeiou":
        regular = f"{first[:-1]}ies"
    singular = {"are": "is", "go": "goes"}.get(first, regular)
    return f"{singular} {rest}".strip()


def _changes(n: int, one: str, many: str, phrase: str) -> str:
    return _sentence_case(f"{count_words(n, one, many)} {_verb(n, phrase)}.")


def _make(kind: Kind, level: Literal["reception", "y1"], rng: random.Random) -> StoryParams:
    high = 10 if level == "reception" else 20
    one, many, where, arrive, leave = rng.choice(_SETTINGS)
    data: dict[str, Any] = {"kind": kind, "unit": many, "level": level}
    plus: dict[str, Any] = {"id": "s1", "op": "+", "args": ["a", "b"]}
    minus: dict[str, Any] = {"id": "s1", "op": "-", "args": ["a", "b"]}
    if kind == "join":
        a = rng.randint(0, high)
        b = rng.randint(0, high - a)
        data |= {
            "text": [_there(a, one, many, where), _changes(b, one, many, arrive), f"How many {many} are there now?"],
            "quantities": {"a": a, "b": b},
            "steps": [plus],
        }
    elif kind == "take":
        a = rng.randint(0, high)
        b = rng.randint(0, a)
        data |= {
            "text": [_there(a, one, many, where), _changes(b, one, many, leave), f"How many {many} are left?"],
            "quantities": {"a": a, "b": b},
            "steps": [minus],
        }
    elif kind == "missing":
        whole = rng.randint(1, high)
        a = rng.randint(0, whole)
        data |= {
            "text": [
                _there(a, one, many, where),
                f"Some more {many} {arrive}.",
                _there(whole, one, many, where).replace("There ", "Now there "),
                f"How many {many} were added?",
            ],
            "quantities": {"a": whole, "b": a},
            "steps": [minus],
        }
    elif kind == "steps":
        a = rng.randint(2, high // 2)
        b = rng.randint(1, high - a)
        c = rng.randint(1, a + b)
        data |= {
            "text": [
                _there(a, one, many, where),
                _changes(b, one, many, arrive),
                _changes(c, one, many, leave),
                f"How many {many} are there now?",
            ],
            "quantities": {"a": a, "b": b, "c": c},
            "steps": [
                {"id": "s1", "op": "+", "args": ["a", "b"], "form": "sentence"},
                {"id": "s2", "op": "-", "args": ["s1", "c"], "form": "sentence"},
            ],
        }
    elif kind == "split":
        total = rng.randint(4, high)
        if rng.random() < 0.6:
            # Three share, so the one rule still leaves several ways; with two it would leave only one.
            gap = rng.randint(1, total - 2)
            data |= {
                "text": [
                    f"Share {count_words(total, one, many)} between Sam, Kim and Lee.",
                    f"Sam gets {count_words(gap, one, many)} more than Kim.",
                ],
                "split": {"total": total, "fields": ["sam", "kim", "lee"], "rules": [f"sam = kim + {gap}"]},
            }
        else:
            data |= {
                "text": [f"Share {count_words(total, one, many)} between Sam and Kim.", "Find two different ways."],
                "split": {"total": total, "fields": ["sam", "kim"], "columns": 2},
            }
    elif kind == "equation_choice":
        a = rng.randint(2, high - 2)
        b = rng.randint(1, high - a)
        right = f"{a} + {b} = {a + b}"
        wrong = [f"{a} + {b} = {a + b + 1}", f"{a} − {b} = {a + b}"]
        choices = [right, *wrong]
        rng.shuffle(choices)
        data |= {
            "text": [_there(a, one, many, where), _changes(b, one, many, arrive), "Which sum matches the story?"],
            "choices": choices,
        }
    else:
        a = rng.randint(1, high // 2)
        data |= {
            "text": [
                f"On two days, {count_words(a, one, many)} {_verb(a, arrive)} each day.",
                f"How many {many} is that altogether?",
            ],
            "answer": 2 * a,
        }
    return StoryParams.model_validate(data)


def build_stimulus(p: StoryParams) -> dict[str, Any]:
    out: dict[str, Any] = {
        "kind": "word_problem_story",
        "story": p.kind,
        "text": list(p.text),
        "scene": [g.model_dump() for g in p.scene],
        "unit": p.unit,
        "instruction": p.instruction,
        "follow_up": p.follow_up,
    }
    # Said only when off, so a release without the field still reads the round.
    if not p.counters:
        out["counters"] = False
    if p.kind == "split":
        split = cast("Split", p.split)
        out["split"] = {"total": split.total, "fields": list(split.fields), "columns": split.columns}
    elif p.kind == "equation_choice":
        out["choices"] = list(p.choices)
    else:
        out["asked"] = [
            {"id": s.id, "form": s.form, **({"operands": len(s.args)} if s.form == "sentence" else {})}
            for s in p.implied_steps
            if s.ask
        ]
    return out


def _item(key: Mapping[str, Any]) -> StoryParams:
    return StoryParams.model_validate(key["item"])


class WordProblemStoryGenerator:
    """Native generator for `strata.maths.word_problem_story@1`; `params.item` plays an authored story."""

    ref = "strata.maths.word_problem_story"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return StoryGeneratorParams

    @property
    def DataModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def ExtensionsModel(self) -> type[BaseModel]:
        return EmptyModel

    @property
    def allowed_mechanics(self) -> frozenset[str]:
        return frozenset({"encode_compose"})

    @property
    def allowed_scoring(self) -> frozenset[str]:
        return frozenset({"verifier_check"})

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]:
        del params, data
        return frozenset()

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        params = drawn(params, rng)
        del ctx, data, step
        p = cast("StoryGeneratorParams", params)
        item = p.item
        if item is None:
            kinds: tuple[Kind, ...] = (
                "join", "take", "missing", "steps", "split", "equation_choice", "count_model",
            )  # fmt: skip
            item = _make(p.kind if p.kind != "any" else rng.choice(kinds), p.level, rng)
        stimulus = build_stimulus(item)
        prompt = format_text(wording.prompt, literal(item.instruction), {})
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, literal(" ".join(item.text)), {}),
            answer=str(example(item)),
            stimulus=stimulus,
            # The default is left out so an older release, which forbids fields it does not know, can still mark the round.
            key={"item": item.model_dump(mode="json", exclude={"counters"} if item.counters else None)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_story(_item(key), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        item = _item(key)
        good = example(item)
        traps: list[TrapResponse] = []
        if item.kind == "split":
            column = dict(good["columns"][0])
            first = next(iter(column))
            column[first] += 1
            traps.append(TrapResponse(response={"columns": [column]}, misconception="wrong_total"))
        elif item.kind == "equation_choice":
            wrong = (good["choice"] + 1) % len(item.choices)
            traps.append(TrapResponse(response={"choice": wrong}, misconception="wrong_equation"))
        else:
            traps.append(TrapResponse(response={"steps": {}}, misconception="incomplete"))
        return SampleResponses(
            valid=(good,),
            invalid=({}, {"steps": "x", "columns": "x", "choice": "x"}),
            traps=tuple(traps),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        item = _item(key)
        issues: list[str] = []
        if not accepts(item, example(item)):
            issues.append("The example response is not accepted.")
        if {"quantities", "steps", "answer", "rules"} & set(built.stimulus):
            issues.append("Stimulus must not leak the key.")
        return issues
