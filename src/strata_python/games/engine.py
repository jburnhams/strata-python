"""Turns, the move log, the computer opponent and replay for the games in `rules.py`.

A game is `(params, events)`: the params fix the seed, so the cards and dice, and replaying the pupil's actions rebuilds
everything else, including the computer's turns. A log that does not come out the same was tampered with. Nothing reads
a clock: `t` is whatever the caller sends, and is not compared."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict
from strata_python.games.rules import RULESETS, GraphTrack, Move, Ruleset, Space, Table, describe_space

__all__ = [
    "Game",
    "GameParams",
    "Player",
    "check_game",
    "example",
    "legal_moves",
    "new_game",
    "play",
    "replay",
]

RulesName = Literal[
    "baskets", "hedgehog", "snails", "turtles", "dog", "birds", "grid", "difference", "mice", "kittens"
]  # fmt: skip
_MAX_EVENTS = 5000
# Only refused actions are unbounded. Logging this many a turn (200 turns at most) leaves room under `_MAX_EVENTS` for
# every legal event, so a long game can always be finished, quit and replayed. Scoring only looks at the first.
_MAX_ILLEGAL_PER_TURN = 10
_ACTIONS = ("draw", "move", "pass", "illegal", "quit")


class Player(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^p[1-4]$")
    colour: str = Field(max_length=20)
    control: Literal["pupil", "computer"]


class BoardSpace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=20, pattern=r"^[^:#]+$")
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    next: tuple[str, ...] = ()
    effect: str | None = None


class Board(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    spaces: tuple[BoardSpace, ...] = Field(min_length=10, max_length=60)
    starts: dict[str, str]
    goal: str

    @model_validator(mode="after")
    def _check(self) -> Board:
        ids = {s.id for s in self.spaces}
        if len(ids) != len(self.spaces):
            raise ValueError("space ids must be distinct.")
        links = [n for s in self.spaces for n in s.next] + [s.effect for s in self.spaces if s.effect]
        if not set(links) | set(self.starts.values()) | {self.goal} <= ids:
            raise ValueError("every link, start and goal must name a space.")
        graph = {s.id: s.next for s in self.spaces}
        done: set[str] = set()
        open_: set[str] = set()

        def walk(node: str) -> None:
            if node in open_:
                raise ValueError("a board must not loop.")
            if node in done:
                return
            open_.add(node)
            for n in graph[node]:
                walk(n)
            open_.discard(node)
            done.add(node)

        for s in ids:
            walk(s)
        if any(s != self.goal and not graph[s] for s in ids):
            raise ValueError("only the goal may be a dead end.")
        return self


_PUPIL_AND_COMPUTER = (
    Player(id="p1", colour="red", control="pupil"),
    Player(id="p2", colour="blue", control="computer"),
)


class GameParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: RulesName
    variant: str | None = Field(default=None, max_length=20)
    players: tuple[Player, ...] = Field(default=_PUPIL_AND_COMPUTER, min_length=2, max_length=4)
    board: Board | None = None
    deck: dict[int, int] | None = None
    dice: int | None = Field(default=None, ge=1, le=2)
    seed: int = Field(default=0, ge=0, le=2**53)
    turn_limit: int = Field(default=60, ge=10, le=200)
    score_mode: Literal["moves", "completion"] | None = None
    # Whether the view names the legal targets, so the board can make them glow.
    hints: bool = True

    @model_validator(mode="after")
    def _check(self) -> GameParams:
        cls = RULESETS[self.rules]
        if self.variant is not None and self.variant not in cls.variants:
            raise ValueError(f"{self.rules} has no variant {self.variant!r}.")
        ids = [p.id for p in self.players]
        if len(set(ids)) != len(ids):
            raise ValueError("player ids must be distinct.")
        if not any(p.control == "pupil" for p in self.players):
            raise ValueError("at least one player must be a pupil.")
        if self.board is not None:
            if not cls.custom_board:
                raise ValueError(f"{self.rules} has a fixed board.")
            if any(i not in self.board.starts for i in ids):
                raise ValueError("the board needs a start for every player.")
        if self.deck is not None:
            if cls.cards is None:
                raise ValueError(f"{self.rules} is played with dice.")
            if not self.deck or any(not 0 <= v <= 6 or not 1 <= n <= 20 for v, n in self.deck.items()):
                raise ValueError("a deck is 1 to 20 each of cards 0 to 6.")
        if self.dice is not None and (cls.cards is not None or self.dice != cls.dice):
            raise ValueError(f"{self.rules} uses {cls.dice or 'no'} dice.")
        return self


def _ruleset(params: GameParams) -> Ruleset:
    cls = RULESETS[params.rules]
    if params.board is not None and issubclass(cls, GraphTrack):
        spaces = [
            Space(
                s.id, s.x, s.y, s.next, "goal" if s.id == params.board.goal else "arrow" if s.effect else None, s.effect
            )
            for s in params.board.spaces
        ]
        return cls(params.variant, (spaces, dict(params.board.starts), params.board.goal))
    return cls(params.variant)


@dataclass(frozen=True)
class _Stamp:
    t: int
    input: str


class Game:
    """One game in progress. `act` is a pupil's action; the computer's turns follow it at once."""

    def __init__(self, params: GameParams) -> None:
        self.params = params
        self.rules = _ruleset(params)
        self.table: Table = self.rules.setup([p.id for p in params.players])
        self.events: list[dict[str, Any]] = []
        self.index = 0
        self.turns = 0
        self.drawn: list[int] | None = None
        self.winners: list[str] = []
        self.over = False
        self.quit = False
        self._rng = random.Random(f"{params.seed}:deck")  # noqa: S311 - a replayable game
        self._deck: list[int] = []
        self._t = 0
        self._run()

    # -- reading --------------------------------------------------

    @property
    def player(self) -> Player:
        return self.params.players[self.index]

    @property
    def phase(self) -> Literal["draw", "move", "over"]:
        return "over" if self.over else "draw" if self.drawn is None else "move"

    def legal(self) -> list[Move]:
        if self.phase != "move":
            return []
        return self.rules.moves(self.table, self.player.id, cast("list[int]", self.drawn))

    def view(self) -> dict[str, Any]:
        """What a board draws: positions, whose turn it is, what was thrown, and (with hints) where it may go."""
        return {
            "rules": self.params.rules,
            "variant": self.params.variant,
            "board": self.rules.kind,
            "dice": self.rules.dice,
            "players": [{**p.model_dump(), "misses": p.id in self.table.skip} for p in self.params.players],
            "spaces": [describe_space(s) for s in self.table.spaces.values()],
            "fences": [list(f) for f in self.rules.fences],
            "goals": dict(self.table.goals),
            "pieces": [{"id": i, "player": self.table.owner[i], "at": s} for i, s in self.table.at.items()],
            "turn": self.player.id,
            "turn_number": self.turns + 1,  # send back as an action's `turn`, so a retry is not replayed
            "phase": self.phase,
            "drawn": None if self.drawn is None else list(self.drawn),
            "can_move": bool(self.legal()) if self.params.hints else None,
            "legal": [{"piece": m.piece, "from": m.source, "to": m.to} for m in self.legal()]
            if self.params.hints
            else [],
            "winners": list(self.winners),
            "over": self.over,
            "events": [dict(e) for e in self.events],
            # Track layouts and the fence are ours, not the source book's, so a teacher may replace them.
            "authored": self.params.board is None,
            "recount": self._recount(),
        }

    def _recount(self) -> dict[str, Any] | None:
        """After a refused action, the throw again with each space it takes a counter over, for counting aloud."""
        if self.phase != "move" or not self.events or self.events[-1]["type"] != "illegal":
            return None
        drawn = cast("list[int]", self.drawn)
        return {
            "turn": self.turns + 1,
            "tries": sum(e["type"] == "illegal" and e["turn"] == self.turns + 1 for e in self.events),
            "drawn": list(drawn),
            "paths": self.rules.walks(self.table, self.player.id, drawn),
        }

    def response(self) -> dict[str, Any]:
        return {
            "rules": self.params.rules,
            "seed": self.params.seed,
            "events": [dict(e) for e in self.events],
            "finished": bool(self.winners),
        }

    # -- playing --------------------------------------------------

    def _log(self, type_: str, stamp: _Stamp, **extra: Any) -> None:
        event: dict[str, Any] = {
            "t": stamp.t, "turn": self.turns + 1, "player": self.player.id, "input": stamp.input, "type": type_
        }  # fmt: skip
        event.update({k: v for k, v in extra.items() if v is not None})
        self.events.append(event)

    def _draw(self) -> list[int]:
        if self.rules.cards is None:
            return [self._rng.randint(1, 6) for _ in range(self.rules.dice)]
        if not self._deck:
            cards = self.params.deck or self.rules.cards
            self._deck = [v for v, n in sorted(cards.items()) for _ in range(n)]
            self._rng.shuffle(self._deck)
        return [self._deck.pop()]

    def _end_turn(self) -> None:
        self.turns += 1
        self.drawn = None
        self.winners = self.rules.winners(self.table)
        if self.winners:
            self._log_win()
            self.over = True
            return
        if self.turns >= self.params.turn_limit:
            self.over = True
            return
        self.index = (self.index + 1) % len(self.params.players)

    def _log_win(self) -> None:
        self.events.append(
            {"t": self._t, "turn": self.turns, "player": self.winners[0], "input": "auto", "type": "win",
             "value": list(self.winners)}
        )  # fmt: skip

    def _do(self, action: Mapping[str, Any], stamp: _Stamp) -> None:
        kind = action.get("type")
        if kind == "quit":
            self._log("quit", stamp)
            self.over = self.quit = True
        elif kind == "draw" and self.phase == "draw":
            self.drawn = self._draw()
            self._log("draw", stamp, value=list(self.drawn))
        elif kind == "pass" and self.phase == "move" and not self.legal():
            self._log("pass", stamp)
            self._end_turn()
        elif kind == "move":
            to, piece = action.get("to"), action.get("piece")
            chosen = next((m for m in self.legal() if m.to == to and piece in (None, m.piece)), None)
            if chosen is None:
                self._illegal(stamp, action)
                return
            self._log("move", stamp, piece=chosen.piece, **{"from": chosen.source, "to": chosen.to})
            for name, who, source, dest in self.rules.apply(
                self.table, self.player.id, chosen, cast("list[int]", self.drawn)
            ):
                self._log("effect", _Stamp(stamp.t, "auto"), value=name, piece=who, **{"from": source, "to": dest})
            self._end_turn()
        elif kind == "pass":
            self._illegal(stamp, action)

    def _illegal(self, stamp: _Stamp, action: Mapping[str, Any]) -> None:
        turn = self.turns + 1
        if sum(e["type"] == "illegal" and e["turn"] == turn for e in self.events) >= _MAX_ILLEGAL_PER_TURN:
            return
        if action.get("type") == "pass":
            self._log("illegal", stamp, value="pass")
            return
        to, piece = action.get("to"), action.get("piece")
        self._log(
            "illegal",
            stamp,
            # A refused piece must not be dropped: no piece means "any piece" on replay. "?" names none.
            piece=None if piece is None else piece if isinstance(piece, str) and len(piece) <= 20 else "?",
            to=to if isinstance(to, str) and len(to) <= 20 else None,
        )

    def act(self, action: Mapping[str, Any], t: int | None = None, input_: str | None = None) -> None:
        """Do one pupil action; a refused move or pass is logged as `illegal` and changes nothing else. A draw out of turn
        phase or an unknown type is ignored unlogged, so a double-tapped die never costs a mark.

        An action may carry the `turn` and `player` it was chosen for (as the view and log give them); if the game has
        moved on, as when a shared board retries a request, it is dropped rather than charged to whoever plays now."""
        if self.over or len(self.events) >= _MAX_EVENTS:
            return
        if (
            action.get("turn", self.turns + 1) != self.turns + 1
            or action.get("player", self.player.id) != self.player.id
        ):
            return
        # A board sends `t` and `input` with the action; an app may pass them itself instead. Nothing is scored on them.
        if t is None:
            sent = action.get("t")
            t = sent if type(sent) is int and sent >= 0 else 0
        if input_ is None:
            input_ = str(action.get("input", "touch"))
        self._t = t
        self._do(action, _Stamp(t, input_ if input_ in ("touch", "pen", "auto") else "touch"))
        self._run()

    def _run(self) -> None:
        """Play the computer's turns, and pass over anyone who misses one, until a pupil has something to do."""
        while not self.over:
            auto = _Stamp(self._t, "auto")
            if self.drawn is None and self.player.id in self.table.skip:
                self.table.skip.discard(self.player.id)
                self._log("effect", auto, value="miss")
                self._end_turn()
            elif self.player.control == "computer":
                self._do(self.choose(), auto)
            else:
                return

    def choose(self) -> dict[str, Any]:
        """The computer's next action: the move that gets furthest, ties broken by the seed."""
        if self.drawn is None:
            return {"type": "draw"}
        moves = self.legal()
        if not moves:
            return {"type": "pass"}
        values = [self.rules.value(self.table, self.player.id, m) for m in moves]
        best = max(values)
        rng = random.Random(f"{self.params.seed}:choice:{len(self.events)}")  # noqa: S311
        pick = rng.choice([m for m, v in zip(moves, values, strict=True) if v == best])
        return {"type": "move", "to": pick.to, "piece": pick.piece}


def new_game(params: GameParams) -> Game:
    return Game(params)


def legal_moves(game: Game) -> list[Move]:
    """The moves the current throw allows (empty before a throw, and when the only answer is "can't go")."""
    return game.legal()


def _action_of(event: Mapping[str, Any]) -> dict[str, Any]:
    kind = event.get("type")
    if kind == "illegal":
        if event.get("value") == "pass":
            return {"type": "pass"}
        return {"type": "move", "to": event.get("to"), "piece": event.get("piece")}
    return {"type": kind, "to": event.get("to"), "piece": event.get("piece")}


_UNCOMPARED = ("t", "input")


def replay(params: GameParams, events: Sequence[object]) -> Game:
    """Rebuild the game from a log; `ValueError` if the rules and seed do not produce that log."""
    if len(events) > _MAX_EVENTS or any(not isinstance(e, Mapping) for e in events):
        raise ValueError("not a move log.")
    log = cast("Sequence[Mapping[str, Any]]", events)
    humans = {p.id for p in params.players if p.control == "pupil"}
    game = Game(params)
    for event in log:
        player = event.get("player")
        if event.get("type") in _ACTIONS and isinstance(player, str) and player in humans:
            if game.over or game.player.id != player:
                raise ValueError("an action out of turn.")
            t = event.get("t")
            game.act(_action_of(event), t if type(t) is int else 0, str(event.get("input"))[:5])

    def strip(entry: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in entry.items() if k not in _UNCOMPARED}

    if [strip(e) for e in game.events] != [strip(e) for e in log]:
        raise ValueError("the log does not replay.")
    return game


def play(
    params: GameParams,
    events: Sequence[object],
    action: Mapping[str, Any],
    t: int | None = None,
    input_: str | None = None,
) -> Game:
    """The stateless server step: replay what has happened, then do one more action."""
    game = replay(params, events)
    game.act(action, t, input_)
    return game


def example(params: GameParams, quit_after: int | None = None) -> dict[str, Any]:
    """A fully legal game with the computer playing the pupils too, as a response."""
    game = Game(params)
    while not game.over:
        if quit_after is not None and game.turns >= quit_after:
            game.act({"type": "quit"})
            break
        game.act(game.choose())
    return game.response()


def _pupil_turns(game: Game) -> list[bool]:
    """For each pupil turn with a committed move or pass, whether the first one was legal."""
    humans = {p.id for p in game.params.players if p.control == "pupil"}
    first: dict[int, bool] = {}
    committed: set[int] = set()
    for e in game.events:
        if e["player"] in humans and e["type"] in ("move", "pass", "illegal"):
            first.setdefault(e["turn"], e["type"] != "illegal")
            if e["type"] != "illegal":
                committed.add(e["turn"])
    return [ok for turn, ok in first.items() if turn in committed]


def check_game(params: GameParams, response: Mapping[str, Any]) -> Verdict:
    """Score legal play, never winning. Reasons: `tampered`, `wrong_game`, `unscored`, `unfinished`, `illegal_move`."""
    events = response.get("events")
    if not isinstance(events, list):
        return Verdict(False, 0.0, "invalid_value")
    seed = response.get("seed")
    if response.get("rules") != params.rules or type(seed) is not int or seed != params.seed:
        return Verdict(False, 0.0, "wrong_game")
    try:
        game = replay(params, cast("list[object]", events))
    except (ValueError, TypeError):
        return Verdict(False, 0.0, "tampered")
    turns = _pupil_turns(game)
    # A game cut off (quit, or out of turns with no winner) counts only once the pupil has had three turns.
    cut_off = game.quit or (game.over and not game.winners)
    if (cut_off and len(turns) < 3) or not turns:
        return Verdict(False, 0.0, "unscored")
    if not game.over:
        return Verdict(False, 0.0, "unfinished")
    completion = params.score_mode == "completion" or (params.score_mode is None and RULESETS[params.rules].completion)
    if completion:
        # Quitting is not completing. A game the turn limit ended still counts: the pupil played all of it.
        if game.quit:
            return Verdict(False, 0.0, "unscored")
        return Verdict(True, 1.0) if len(turns) >= 3 else Verdict(False, 0.0, "unscored")
    score = sum(turns) / len(turns)
    return Verdict(True, 1.0) if score == 1 else Verdict(False, score, "illegal_move")
