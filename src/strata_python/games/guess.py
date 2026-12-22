"""The `guess` rules (MEP board-games spec): a hidden number or logic shape, found by yes/no questions.

It is not a counter game (no cards, dice or board), so it stands beside `engine.py` rather than inside it, with the same
`play`, `replay`, `example` and `check_game` shapes. A game is `(params, events)`: replaying the pupil's actions against
the secret rebuilds every answer. The secret is in the params (server side) and never in `view()` until the game ends.

The pupil does the reasoning, so nothing is ruled out for them: `mark` sets the candidates they have crossed out (the
whole set each time, so sending a smaller one is the undo), and only a wrong guess removes a candidate. Nobody is scored
on strategy, and only a wholly unknown action is ignored; a refused one is logged `illegal` and costs no turn."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict

__all__ = [
    "GuessGame",
    "GuessParams",
    "LogicShape",
    "check_game",
    "example",
    "new_game",
    "play",
    "replay",
    "turns_needed",
]

Candidate = int | str
Question = Literal["odd", "even", "lt", "gt", "eq", "digits", "shape", "colour", "size", "is"]
_NUMBER: tuple[Question, ...] = ("odd", "even", "lt", "gt", "eq", "digits")
_SHAPE: tuple[Question, ...] = ("shape", "colour", "size", "is")
_MAX_EVENTS = 1000
_MAX_ILLEGAL = 100
# Marks and refusals are the only actions that cost no turn. Capping both well under `_MAX_EVENTS` leaves room for every
# turn and a quit, so no log can fill up and leave a game that cannot be finished.
_MAX_MARKS = 500


class LogicShape(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=20)
    shape: str = Field(min_length=1, max_length=20)
    colour: str = Field(min_length=1, max_length=20)
    size: str = Field(min_length=1, max_length=20)


class GuessParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: Literal["guess"] = "guess"
    domain: Literal["number", "shape"]
    range: tuple[int, int] | None = None
    shapes: tuple[LogicShape, ...] | None = None
    questions: tuple[Question, ...] = Field(min_length=1, max_length=6)
    secret: Candidate | None = None
    seed: int = Field(default=0, ge=0, le=2**53)
    turn_limit: int = Field(default=12, ge=3, le=30)

    @model_validator(mode="after")
    def _check(self) -> GuessParams:
        if self.domain == "number":
            if self.range is None or self.shapes is not None:
                raise ValueError("a number game has a range and no shapes.")
            if not 0 <= self.range[0] < self.range[1] <= 99:
                raise ValueError("the range is 0 <= lo < hi <= 99.")
        else:
            if self.shapes is None or self.range is not None or not 4 <= len(self.shapes) <= 24:
                raise ValueError("a shape game has 4 to 24 shapes and no range.")
            if len({s.id for s in self.shapes}) != len(self.shapes):
                raise ValueError("shape ids must be distinct.")
            if len({(s.shape, s.colour, s.size) for s in self.shapes}) != len(self.shapes):
                raise ValueError("no two shapes may look the same.")
        allowed = _NUMBER if self.domain == "number" else _SHAPE
        if len(set(self.questions)) != len(self.questions) or not set(self.questions) <= set(allowed):
            raise ValueError(f"the questions of a {self.domain} game are distinct ones of {allowed}.")
        if self.secret is not None and self.candidate(self.secret) is None:
            raise ValueError("the secret must be one of the candidates.")
        if _split(self, self.candidates()) is None:
            raise ValueError("no question tells any two candidates apart.")
        need = turns_needed(self)
        if need > self.turn_limit:
            raise ValueError(f"this range and these questions need a turn_limit of at least {need}.")
        return self

    def candidates(self) -> tuple[Candidate, ...]:
        if self.range is not None:
            return tuple(range(self.range[0], self.range[1] + 1))
        return tuple(s.id for s in self.shapes or ())

    def candidate(self, value: object) -> Candidate | None:
        """`value` as a candidate, or None; a bool or a float is not a number."""
        if type(value) is not (int if self.domain == "number" else str):
            return None
        return next((c for c in self.candidates() if c == value), None)


def _values(params: GuessParams, question: Question) -> list[Any]:
    """Every value `question` may be asked with; [None] for a question that takes none."""
    if question in ("odd", "even"):
        return [None]
    if question == "digits":
        return [1, 2]
    if question in ("lt", "gt", "eq", "is"):
        return list(params.candidates())
    return sorted({cast("str", getattr(s, question)) for s in params.shapes or ()})


def _answer(params: GuessParams, question: Question, value: Any, candidate: Candidate) -> bool:
    match question:
        case "odd":
            return cast("int", candidate) % 2 == 1
        case "even":
            return cast("int", candidate) % 2 == 0
        case "lt":
            return cast("int", candidate) < value
        case "gt":
            return cast("int", candidate) > value
        case "eq" | "is":
            return candidate == value
        case "digits":
            return len(str(candidate)) == value
        case "shape" | "colour" | "size":
            return any(s.id == candidate and getattr(s, question) == value for s in params.shapes or ())


def _parse_question(params: GuessParams, raw: object) -> tuple[Question, Any] | None:
    """`["lt", 5]` or `["odd"]`, when it is a listed question with a value of the domain."""
    if not isinstance(raw, list | tuple):
        return None
    parts = list(cast("Sequence[object]", raw))
    if not parts or parts[0] not in params.questions:
        return None
    question = cast("Question", str(parts[0]))
    if question in ("odd", "even"):
        return (question, None) if len(parts) == 1 else None
    if len(parts) != 2:
        return None
    value = parts[1]
    return next(((question, v) for v in _values(params, question) if type(v) is type(value) and v == value), None)


def _split(params: GuessParams, pool: Sequence[Candidate]) -> tuple[Question, Any] | None:
    """The question that halves `pool` best, or None when none tells any two apart."""
    best: tuple[int, tuple[Question, Any]] | None = None
    for question in params.questions:
        for value in _values(params, question):
            yes = sum(_answer(params, question, value, c) for c in pool)
            worst = max(yes, len(pool) - yes)
            if worst < len(pool) and (best is None or worst < best[0]):
                best = (worst, (question, value))
    return best and best[1]


def turns_needed(params: GuessParams) -> int:
    """The most turns a sensible player (best halving question, then guess) needs, over every secret.

    Greedy rather than exhaustive: an optimal tree could in rare cases be a turn shallower, never deeper."""

    def need(pool: Sequence[Candidate]) -> int:
        chosen = _split(params, pool) if len(pool) > 1 else None
        if chosen is None:
            return len(pool)  # guess them one at a time
        sides = [tuple(c for c in pool if _answer(params, *chosen, c) is side) for side in (True, False)]
        return 1 + max(need(side) for side in sides)

    return need(params.candidates())


def _wire(question: tuple[Question, Any]) -> list[Any]:
    return [question[0]] if question[1] is None else list(question)


class GuessGame:
    """One game in progress; there is one player, the pupil, and the device holds the secret."""

    def __init__(self, params: GuessParams) -> None:
        self.params = params
        drawn = random.Random(f"{params.seed}:secret").choice(params.candidates())  # noqa: S311 - a replayable game
        self.secret: Candidate = drawn if params.secret is None else params.secret
        self.events: list[dict[str, Any]] = []
        self.turns = 0
        self.asked = 0
        self.crossed: list[Candidate] = []
        self.wrong: list[Candidate] = []
        self.solved = False
        self.quit = False

    @property
    def over(self) -> bool:
        return self.solved or self.quit or self.turns >= self.params.turn_limit

    def view(self) -> dict[str, Any]:
        """What a board draws. `secret` appears only once the game is over."""
        p = self.params
        out: dict[str, Any] = {"rules": "guess", "domain": p.domain, "questions": list(p.questions)}
        if p.range is not None:
            out["range"] = list(p.range)
        else:
            out["shapes"] = [s.model_dump() for s in p.shapes or ()]
        out |= {
            "turn_number": self.turns + 1,
            "turn_limit": p.turn_limit,
            "crossed": list(self.crossed),
            "wrong_guesses": list(self.wrong),
            "solved": self.solved,
            "over": self.over,
            "events": [dict(e) for e in self.events],
        }
        if self.over:
            out["secret"] = self.secret
        return out

    def response(self) -> dict[str, Any]:
        return {
            "rules": "guess",
            "seed": self.params.seed,
            "events": [dict(e) for e in self.events],
            "finished": self.solved,
        }

    def _log(self, type_: str, value: object, t: int, input_: str, **extra: Any) -> None:
        self.events.append(
            {"t": t, "turn": self.turns + 1, "player": "p1", "input": input_, "type": type_, "value": value, **extra}
        )

    def act(self, action: Mapping[str, Any], t: int | None = None, input_: str | None = None) -> None:
        """Do one action: `ask`, `mark`, `guess` or `quit`. An action may carry the `turn` it was chosen for, and is
        dropped if the game has moved on."""
        if self.over or len(self.events) >= _MAX_EVENTS or action.get("turn", self.turns + 1) != self.turns + 1:
            return
        kind, raw = action.get("type"), action.get("value")
        if t is None:
            sent = action.get("t")
            t = sent if type(sent) is int and sent >= 0 else 0
        if input_ is None:
            input_ = str(action.get("input", "touch"))
        input_ = input_ if input_ in ("touch", "pen") else "touch"
        items: list[object] = list(cast("list[object]", raw)) if isinstance(raw, list) else []
        if kind == "quit":
            self._log("quit", None, t, input_)
            self.quit = True
        elif kind == "ask":
            question = _parse_question(self.params, cast("object", raw))
            if question is None:
                self._illegal(kind, t, input_)
                return
            self._log("ask", _wire(question), t, input_, answer=_answer(self.params, *question, self.secret))
            self.turns += 1
            self.asked += 1
        elif kind == "mark":
            marked = [self.params.candidate(v) for v in items[:100]]
            if (
                not isinstance(cast("object", raw), list)
                or len(items) > 100
                or None in marked
                or len(set(marked)) != len(marked)
            ):
                self._illegal(kind, t, input_)
                return
            if sum(e["type"] == "mark" for e in self.events) >= _MAX_MARKS:
                return
            self.crossed = cast("list[Candidate]", marked)
            self._log("mark", list(self.crossed), t, input_)
        elif kind == "guess":
            guess = self.params.candidate(items[0]) if len(items) == 1 else None
            if guess is None or guess in self.wrong:
                self._illegal(kind, t, input_)
                return
            self._log("guess", [guess], t, input_, answer=guess == self.secret)
            self.turns += 1
            if guess == self.secret:
                self.solved = True
            else:
                self.wrong.append(guess)
        elif kind == "illegal":  # a refusal already in a log, kept as it was
            self._illegal(str(cast("object", raw)), t, input_)

    def _illegal(self, what: str, t: int, input_: str) -> None:
        if sum(e["type"] == "illegal" for e in self.events) < _MAX_ILLEGAL:
            self._log("illegal", what if what in ("ask", "mark", "guess") else "?", t, input_)


def new_game(params: GuessParams) -> GuessGame:
    return GuessGame(params)


_DERIVED = ("turn", "player", "answer")


def replay(params: GuessParams, events: Sequence[object]) -> GuessGame:
    """Rebuild a game from a log of at least `type` and `value`; `ValueError` if an event could not have happened or a
    `turn`, `player` or `answer` it carries is not the true one."""
    if len(events) > _MAX_EVENTS or any(not isinstance(e, Mapping) for e in events):
        raise ValueError("not a move log.")
    game = GuessGame(params)
    for event in cast("Sequence[Mapping[str, Any]]", events):
        before = len(game.events)
        t = event.get("t")
        game.act(
            {"type": event.get("type"), "value": event.get("value")},
            t if type(t) is int else 0,
            str(event.get("input"))[:5],
        )
        if len(game.events) == before:
            raise ValueError("an action the game would not take.")
        made = game.events[-1]
        if made["type"] != event.get("type") or made["value"] != event.get("value"):
            raise ValueError("the log does not replay.")
        if any(k in event and (k not in made or event[k] != made[k]) for k in _DERIVED):
            raise ValueError("the log does not replay.")
    return game


def play(
    params: GuessParams,
    events: Sequence[object],
    action: Mapping[str, Any],
    t: int | None = None,
    input_: str | None = None,
) -> GuessGame:
    """The stateless server step: replay what has happened, then do one more action."""
    game = replay(params, events)
    game.act(action, t, input_)
    return game


def example(params: GuessParams, choose: Callable[[GuessGame], Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """A whole game played by halving, as a response."""
    game = GuessGame(params)
    pool: list[Candidate] = list(params.candidates())
    while not game.over:
        if choose is not None:
            game.act(choose(game))
            continue
        chosen = _split(params, pool if len(pool) > 1 else params.candidates())
        if chosen is not None and (len(pool) > 1 or not game.asked):
            game.act({"type": "ask", "value": _wire(chosen)})
            said = game.events[-1]["answer"]
            pool = [c for c in pool if _answer(params, *chosen, c) is said]
        else:
            game.act({"type": "guess", "value": [pool[0]]})
            pool = pool[1:]
    return game.response()


def check_game(params: GuessParams, response: Mapping[str, Any]) -> Verdict:
    """Completion only: a right guess after at least one question. Reasons: `invalid_value`, `wrong_game`, `tampered`,
    `unscored` (lucky guess, turn limit or quit), `unfinished`."""
    events = response.get("events")
    if not isinstance(events, list):
        return Verdict(False, 0.0, "invalid_value")
    seed = response.get("seed")
    if response.get("rules") != "guess" or type(seed) is not int or seed != params.seed:
        return Verdict(False, 0.0, "wrong_game")
    try:
        game = replay(params, cast("list[object]", events))
    except (ValueError, TypeError):
        return Verdict(False, 0.0, "tampered")
    if not game.over:
        return Verdict(False, 0.0, "unfinished")
    return Verdict(True, 1.0) if game.solved and game.asked else Verdict(False, 0.0, "unscored")
