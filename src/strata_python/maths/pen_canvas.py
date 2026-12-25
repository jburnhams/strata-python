"""Exercise generator `strata.maths.pen_canvas@1`: draw, colour, stamp, ring, join or trace on a printed scene.

The engine (`strata_python.pen_canvas`) owns the parameters, the generated scenes and the scoring; this is the family contract
round it. `params.authored` gives a hand-written round (the only way to make a `route`); otherwise a `colour`, `place`,
`join`, `select` or `trace` round is generated. The response kind is `canvas`: the recorded events, replayed here."""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict

from strata_python import pen_canvas as surface
from strata_python.exercises import Verdict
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

__all__ = ["PenCanvasGenerator", "PenCanvasParams", "check_canvas"]


class PenCanvasParams(PooledParams):
    model_config = ConfigDict(extra="forbid", frozen=True)

    task: Literal["any", "colour", "place", "join", "select", "trace"] = "any"
    authored: surface.CanvasParams | None = None


def check_canvas(params: surface.CanvasParams, response: object) -> Verdict:
    """Replay and judge; `score` is the share of tasks passed and `reason` the first failing task's."""
    try:
        result = surface.interpret(params, response)
    except surface.InkError as error:
        return Verdict(False, 0.0, error.reason)
    passed = sum(t.passed for t in result.tasks)
    failed = next((t for t in result.tasks if not t.passed), None)
    return Verdict(failed is None, passed / len(result.tasks), None if failed is None else failed.reason)


def _canvas(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {"kind": "canvas", "version": 1, "events": events, "submittedAt": 60000}


def _traps(params: surface.CanvasParams, solved: dict[str, Any]) -> list[TrapResponse]:
    """Near misses whose reason is certain from the task's own rule."""
    events = cast("list[dict[str, Any]]", solved["events"])
    traps = [TrapResponse(response=_canvas([]), misconception="empty")]
    if len(params.tasks) != 1:
        return traps
    task = params.tasks[0]
    nxt = len(events) + 1
    extra: dict[str, Any] | None = None
    reason = ""
    if isinstance(task, surface.PlaceTask) and task.count is not None and params.stamp:
        high = task.count if isinstance(task.count, int) else task.count.max
        low = task.count if isinstance(task.count, int) else task.count.min
        region = next(r for r in params.scene.regions if r.id == task.region).polygon
        at = [sum(p[0] for p in region) / len(region), sum(p[1] for p in region) / len(region)]
        many = [
            {"seq": nxt + i, "t": 0, "type": "stamp", "id": f"x{i}", "kind": params.stamp.kind, "at": at}
            for i in range(high - low + 1)
        ]
        traps.append(TrapResponse(response=_canvas([*events, *many]), misconception="too_many"))
    elif isinstance(task, surface.ColourTask) and isinstance(task.rule, surface.ColourRule) and task.rule.counts:
        traps.append(TrapResponse(response=_canvas(events[1:]), misconception="wrong_count" if events[1:] else "empty"))
    elif isinstance(task, surface.SelectTask) and task.correct is not None:
        wrong = next((i for i in task.targets if i not in task.correct), None)
        if wrong is not None:
            shape = next(o for o in params.scene.objects if o.id == wrong).shape
            points = [[x, y, i * 10] for i, (x, y) in enumerate(surface.mark_path(shape, task.mark))]
            extra = {"seq": nxt, "t": 900000, "type": "stroke", "pointer": "pen", "ink": params.inks[0]}
            extra["points"] = points
            reason = "extra"
            if task.mark == "any":
                extra["points"] = [[sum(p[0] for p in shape) / len(shape), sum(p[1] for p in shape) / len(shape), 0]]
    elif isinstance(task, surface.JoinTask) and task.pairs is not None:
        right = [(a, b) for a, b, _ in task.wanted()]
        wrong_pair = next(((a, b) for a in task.left for b in task.right if (a, b) not in right), None)
        if wrong_pair is not None:
            ends: list[list[float]] = []
            for ident in wrong_pair:
                shape = next(o for o in params.scene.objects if o.id == ident).shape
                xs, ys = [p[0] for p in shape], [p[1] for p in shape]
                ends.append([(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, 0])
            extra = {"seq": nxt, "t": 900000, "type": "stroke", "pointer": "pen", "ink": params.inks[0]}
            extra["points"] = ends
            reason = "mismatch"
    elif isinstance(task, surface.TraceTask) and task.paths and not task.copies:
        short = [dict(events[0], points=events[0]["points"][:2])]
        traps.append(TrapResponse(response=_canvas(short), misconception="incomplete"))
    if extra is not None:
        traps.append(TrapResponse(response=_canvas([*events, extra]), misconception=reason))
    # An authored scene can make a near miss pass or fail another way: offer only those that fail as named.
    return [t for t in traps if check_canvas(params, t.response).reason == t.misconception]


class PenCanvasGenerator:
    """Native generator for `strata.maths.pen_canvas@1`."""

    ref = "strata.maths.pen_canvas"
    version = 1
    response_kind = "canvas"

    @property
    def ParamsModel(self) -> type[BaseModel]:
        return PenCanvasParams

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
        return frozenset({"instruction"})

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
        p = cast("PenCanvasParams", params)
        canvas = p.authored or surface.generate(rng, p.task)
        prompt = format_text(wording.prompt, canvas.instruction, {"instruction": canvas.instruction})
        say = format_text(wording.say, prompt, {"instruction": canvas.instruction})
        stimulus = surface.stimulus(canvas)
        stimulus["instruction"] = prompt
        return BuiltRound(
            prompt=prompt,
            say=say,
            answer=None,
            stimulus=stimulus,
            key={"canvas": canvas.model_dump(mode="json", by_alias=True)},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return check_canvas(surface.CanvasParams.model_validate(key["canvas"]), response)

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        del built
        params = surface.CanvasParams.model_validate(key["canvas"])
        solved = surface.solve(params)
        return SampleResponses(
            valid=(solved,),
            invalid=({"kind": "canvas", "version": 1, "events": "x"}, {}),
            traps=tuple(_traps(params, solved)),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> list[str]:
        issues: list[str] = []
        params = surface.CanvasParams.model_validate(key["canvas"])
        if not surface.accepts(params, surface.solve(params)):
            issues.append("The round's own solution does not pass.")
        text = repr(built.stimulus)
        for word in (
            "'correct'",
            "'pairs'",
            "'rule'",
            "'count'",
            "'group':",
            "'paths'",
            "'relate'",
            "'inkAt'",
            "'optional'",
            "'rank':",
            "'groups':",
            "'sizes':",
            "'require':",
        ):
            if word in text:
                issues.append(f"Stimulus must not leak {word}.")
        return issues
