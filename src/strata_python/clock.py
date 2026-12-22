"""A settable clock face: the pupil moves the hands, and the final setting is judged (MEP `clock-and-calendar` spec).

    grade(ClockSpec(target={"hour": 9, "minute": 0}), {"hour": 9, "minute": 0}).correct

Only whole hours are built: `step_minutes` 30 and 15 are reserved. The response is the authority; `events` only say
whether the hands were moved or Done was tapped. Pure standard library and pydantic, no clock."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.exercises import Verdict

__all__ = ["ClockFace", "ClockSpec", "ClockTime", "example_response", "grade", "stimulus"]

_MAX_EVENTS = 500
_NUMERALS = (12, 3, 6, 9)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClockTime(_Model):
    hour: int = Field(ge=1, le=12)
    minute: int = Field(default=0, ge=0, le=59)


class ClockFace(_Model):
    start: ClockTime = ClockTime(hour=12)


class ClockSpec(_Model):
    face: ClockFace = ClockFace()
    target: ClockTime
    step_minutes: Literal[60] = 60
    hands: Literal["both", "hour"] = "both"
    prompt: str = Field(default="Set the clock.", min_length=1, max_length=200)

    @model_validator(mode="after")
    def _check(self) -> ClockSpec:
        if self.target.minute % self.step_minutes or self.face.start.minute % self.step_minutes:
            raise ValueError(f"minutes must be a multiple of step_minutes ({self.step_minutes}).")
        return self


def stimulus(spec: ClockSpec) -> dict[str, Any]:
    """What the board draws: the hands as first shown and never the target."""
    return {
        "kind": "clock_set",
        "prompt": spec.prompt,
        "instruction": spec.prompt,
        "clock": {"numerals": list(_NUMERALS), "hour": spec.face.start.hour, "minute": spec.face.start.minute},
        "step_minutes": spec.step_minutes,
        "hands": spec.hands,
    }


def example_response(spec: ClockSpec) -> dict[str, Any]:
    """A correct response, with the Done tap a target equal to the start needs."""
    return {"hour": spec.target.hour, "minute": spec.target.minute, "events": [{"type": "done"}]}


def _event_types(raw: object) -> set[object] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, str) or len(cast("Sequence[object]", raw)) > _MAX_EVENTS:
        return None
    items = cast("Sequence[object]", raw)
    if not all(isinstance(e, Mapping) for e in items):
        return None
    return {str(cast("Mapping[str, object]", e).get("type")) for e in items}


def grade(spec: ClockSpec, response: Mapping[str, Any]) -> Verdict:
    """Judge `{"hour": h, "minute": m, "events": [...]}`; the hour compares modulo 12."""
    if not response:
        return Verdict(False, 0.0, "empty")
    hour, minute = response.get("hour"), response.get("minute")
    events = _event_types(response.get("events", []))
    if type(hour) is not int or type(minute) is not int or events is None:
        return Verdict(False, 0.0, "invalid_value")
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return Verdict(False, 0.0, "invalid_value")
    start, target = spec.face.start, spec.target
    # Untouched hands are no answer, unless Done confirms that the start is what was meant.
    if (hour % 12, minute) == (start.hour % 12, start.minute) and not events & {"set", "done"}:
        return Verdict(False, 0.0, "empty")
    if (hour % 12, minute) == (target.hour % 12, target.minute):
        return Verdict(True, 1.0)
    # Long hand on the hour's numeral and short hand on 12. Named before the step check, which it would also fail.
    if spec.hands == "both" and target.minute == 0 and hour % 12 == 0 and minute == target.hour % 12 * 5 != 0:
        return Verdict(False, 0.0, "hands_swapped")
    if minute % spec.step_minutes or (spec.hands == "hour" and minute != start.minute):
        return Verdict(False, 0.0, "invalid_value")
    return Verdict(False, 0.0, "wrong_hour" if hour % 12 != target.hour % 12 else "wrong_minute")
