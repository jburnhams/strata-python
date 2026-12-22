"""`strata.maths.game_engine@1`: a dot-card or dice game as a round (MEP game-engine spec).

The play itself is `strata_python.games`; this wraps it as a generator so a game is a round like any other. The stimulus
is the opening board. The app steps the game with `games.engine.play` and sends each new view to the board; the finished
response is judged by replaying it from the seed."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, cast, get_args

from pydantic import BaseModel, ConfigDict

from strata_python.exercises import Verdict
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

__all__ = ["GameEngineGenerator", "GameEngineParams"]


class GameEngineParams(BaseModel):
    """Either an authored `game` (its seed kept) or a random one, optionally of one `rules`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    game: GameParams | None = None
    rules: RulesName | None = None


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
        del ctx, data, step
        g = cast("GameEngineParams", params)
        game = g.game or GameParams(rules=g.rules or rng.choice(get_args(RulesName)), seed=rng.randrange(2**31))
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
        return check_game(GameParams.model_validate(key["params"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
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
        params = GameParams.model_validate(key["params"])
        verdict = check_game(params, example(params))
        issues: list[str] = []
        if not verdict.correct and verdict.reason != "unscored":
            issues.append(f"A legal game does not pass: {verdict.reason}.")
        if built.stimulus["view"] != new_game(params).view():
            issues.append("The opening view does not replay.")
        return issues
