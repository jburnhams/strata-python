"""`strata.maths.game_engine@1`: a dot-card or dice game as a round (MEP game-engine spec).

The play itself is `strata_python.games`; this wraps it as a generator so a game is a round like any other. The stimulus
is the opening board. The app steps the game with `games.engine.play` (`games.guess.play` for the `guess` rules) and
sends each new view to the board; the finished response is judged by replaying it from the seed."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, Literal, cast, get_args

from pydantic import BaseModel, ConfigDict

from strata_python.exercises import Verdict
from strata_python.games import guess
from strata_python.games.engine import GameParams, RulesName, check_game, example, new_game
from strata_python.maths._common import format_text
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

__all__ = ["GameEngineGenerator", "GameEngineParams"]


class GameEngineParams(PooledParams):
    """Either an authored `game` (its seed kept) or a random one, optionally of one `rules`.

    A random round without `rules` is one of the counter games; `guess` is only made when asked for."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    game: GameParams | guess.GuessParams | None = None
    rules: RulesName | Literal["guess"] | None = None


_PROMPTS: dict[str, str] = {
    "baskets": "Take a card. Put your counter on a basket with that many raspberries. First to five wins.",
    "hedgehog": "Take a card and fill that many circles. You must fit them all.",
    "snails": "Take a card. Put a counter on a snail with that many places.",
    "turtles": "Take a card and move one less than the number. Get home exactly.",
    "dog": "Throw the die and move to the bone. You must land on it exactly.",
    "birds": "Throw the die and move the foot that is behind. Get both feet home.",
    "grid": "Odd numbers go left or right. Even numbers go up or down. Reach the other side.",
    "difference": "Throw two dice and move the difference. Get home exactly.",
    "mice": "Throw two dice, choose one number and get into the hole exactly.",
    "kittens": "Move your number, or six take away your number. Do not cross the fence. Reach the milk exactly.",
}


_VARIANT_PROMPTS: dict[tuple[str, str], str] = {
    ("hedgehog", "remove"): "Take a card and clear that many circles. You must clear them all.",
    ("dog", "plus_one"): "Throw the die, add one, and move to the bone. You must land on it exactly.",
}
_GUESS_PROMPTS = {
    "number": "I am thinking of a number. Ask yes or no questions to find it.",
    "shape": "I am thinking of a shape. Ask yes or no questions to find it.",
}


def _random_guess(rng: random.Random) -> guess.GuessParams:
    low, high = rng.choice(((0, 8), (10, 20)))
    return guess.GuessParams(
        domain="number", range=(low, high), questions=("odd", "even", "lt", "gt", "eq", "digits"),
        seed=rng.randrange(2**31),
    )  # fmt: skip


def _guess_round(game: guess.GuessParams, wording: Wording, rng: random.Random) -> BuiltRound:
    # The game's seed goes to the browser, so the secret is drawn apart from it and kept in the key. This hides nothing
    # from whoever holds the round's own seed (the templates API publishes it, as for every made-up round); an app
    # where that matters keeps the round seed to itself or authors a `secret`.
    if game.secret is None:
        game = game.model_copy(update={"secret": rng.choice(game.candidates())})
    prompt = format_text(wording.prompt, _GUESS_PROMPTS[game.domain], {})
    return BuiltRound(
        prompt=prompt,
        say=format_text(wording.say, prompt, {}),
        stimulus={
            "kind": "game_engine",
            "prompt": prompt,
            "seed": game.seed,
            "view": guess.new_game(game).view(),
        },
        key={"params": game.model_dump(mode="json")},
    )


def _guess_samples(params: guess.GuessParams) -> SampleResponses:
    good = guess.example(params)
    events = cast("list[dict[str, Any]]", good["events"])
    forged = [dict(e) for e in events]
    asked = next(e for e in forged if e["type"] == "ask")
    asked["answer"] = not asked["answer"]
    return SampleResponses(
        valid=(good,),
        invalid=({}, {**good, "events": "x"}, {**good, "seed": params.seed + 1}),
        traps=(TrapResponse({**good, "events": forged}, "tampered"),),
    )


class GameEngineGenerator:
    """Native generator for `strata.maths.game_engine@1`."""

    ref = "strata.maths.game_engine"
    version = 1

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return GameEngineParams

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
        g = cast("GameEngineParams", params)
        if isinstance(g.game, guess.GuessParams):
            return _guess_round(g.game, wording, rng)
        if g.game is None and g.rules == "guess":
            return _guess_round(_random_guess(rng), wording, rng)
        game = g.game or GameParams(
            rules=cast("RulesName | None", g.rules) or rng.choice(get_args(RulesName)), seed=rng.randrange(2**31)
        )
        prompt = format_text(
            wording.prompt, _VARIANT_PROMPTS.get((game.rules, game.variant or ""), _PROMPTS[game.rules]), {}
        )
        return BuiltRound(
            prompt=prompt,
            say=format_text(wording.say, prompt, {}),
            stimulus={"kind": "game_engine", "prompt": prompt, "seed": game.seed, "view": new_game(game).view()},
            key={"params": game.model_dump(mode="json")},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        if key["params"]["rules"] == "guess":
            return guess.check_game(guess.GuessParams.model_validate(key["params"]), response)
        return check_game(GameParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        if key["params"]["rules"] == "guess":
            return _guess_samples(guess.GuessParams.model_validate(key["params"]))
        params = GameParams.model_validate(key["params"])
        good = example(params)
        events = cast("list[dict[str, Any]]", good["events"])
        forged = [dict(e) for e in events]
        drawn = next(e for e in forged if e["type"] == "draw")
        drawn["value"] = [drawn["value"][0] + 1, *drawn["value"][1:]]
        # A game too short to score is neutral, not a pass.
        unscored = check_game(params, good).reason == "unscored"
        return SampleResponses(
            valid=() if unscored else (good,),
            neutral=(good,) if unscored else (),
            invalid=({}, {**good, "events": "x"}, {**good, "seed": params.seed + 1}),
            traps=(TrapResponse({**good, "events": forged}, "tampered"),),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        if key["params"]["rules"] == "guess":
            asked = guess.GuessParams.model_validate(key["params"])
            found = [] if guess.check_game(asked, guess.example(asked)).correct else ["A sensible game does not pass."]
            if built.stimulus["view"] != guess.new_game(asked).view() or "secret" in built.stimulus["view"]:
                found.append("The opening view does not replay, or shows the secret.")
            return found
        params = GameParams.model_validate(key["params"])
        verdict = check_game(params, example(params))
        issues: list[str] = []
        if not verdict.correct and verdict.reason != "unscored":
            issues.append(f"A legal game does not pass: {verdict.reason}.")
        if built.stimulus["view"] != new_game(params).view():
            issues.append("The opening view does not replay.")
        return issues
