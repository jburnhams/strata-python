"""The plain data of a decision: what could be offered, the fixed numbers it was scored with, and what was recorded."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast

Mode = Literal["single", "sample", "rank", "slate"]
Presentation = Literal["assigned", "chosen", "autoplay"]  # how the person came to it; changes what a "yes" means
Method = Literal["rule", "uniform-slice", "fixed-order"]


def _unit(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:  # also refuses NaN
        raise ValueError(f"{name} must be between 0 and 1, not {value}")


@dataclass(frozen=True)
class Activity:
    """Something that could be offered now: a candidate."""

    id: str
    desirability: float | None = None  # the app's own value of doing it, 0 to 1; None takes the preset's prior
    accept: float = 1.0  # predicted chance it is taken up; 1 while nothing predicts it
    fulfilment: float = 1.0  # predicted share of its point achieved once taken up
    cost: float = 0.0  # time or effort, on the scale of the worth it is taken from
    order: float = 0.0  # its place in the fixed order used when adaptive choice is off; lower first
    rest: bool = False  # stopping or pausing: never filtered out or scored, always offered beside the pick
    # Request-time facts worth keeping with the decision (a later model is fitted on them). Never anything learnt
    # only after the choice, and nothing the app would not want stored. JSON values only, as the log keeps them.
    features: Mapping[str, Any] = field(default_factory=dict[str, Any])
    # The slice draws uniformly over the groups first, then the activities in a group, so a group with many members
    # (a subject area with many kinds of round) does not take the whole slice. Single picks only.
    group: str | None = None
    # An app with its own scoring (a curriculum service with learner models, say) passes the finished score here, on
    # any scale, and the rule is is not applied. Draws by temperature are in these units.
    utility: float | None = None
    # How much it has been shown lately, as a decayed count (`decayed_exposure`): 0 never, 1 once just now. The rule's
    # score is discounted by it (`Preset.fatigue`); an app's own `utility` is not, so it applies the discount itself.
    exposure: float = 0.0
    # Both after `group`, so a call that gave fields by position before keeps its meaning.

    def __post_init__(self) -> None:
        _unit("accept", self.accept)
        _unit("fulfilment", self.fulfilment)
        if self.desirability is not None:
            _unit("desirability", self.desirability)
        if not (math.isfinite(self.cost) and math.isfinite(self.order)):
            raise ValueError("cost and order must be finite")
        if self.utility is not None and not math.isfinite(self.utility):
            raise ValueError("utility must be finite")
        if not (math.isfinite(self.exposure) and self.exposure >= 0):
            raise ValueError("exposure must be finite and not negative")
        try:  # here, where the app made it, not when the log fails to write it
            json.dumps(dict(self.features), allow_nan=False, sort_keys=True)
        except (TypeError, ValueError) as e:
            raise ValueError(f"features must be JSON values: {e}") from None


@dataclass(frozen=True)
class Preset:
    """A surface's fixed numbers. `version` names them in every decision, so change it whenever one of them changes:
    these are set by a person and reviewed, never learnt."""

    version: str
    desirability_weight: float = 1.0
    cost_weight: float = 1.0
    desirability_prior: float = 0.5  # for an activity with no value: unknown is not worthless
    slice_share: float = 0.05  # the share of decisions drawn uniformly from the shortlist, to measure the rule by
    shortlist: int | None = 4  # how many of the best the slice draws from; None: every eligible activity
    # A single pick is drawn by softmax of the scores at this temperature, for variety: 0 always takes the best. In
    # score units, so small next to the gaps between scores. Slates and rankings are not affected.
    temperature: float = 0.0
    # The rule's score is multiplied by exp(-fatigue x exposure), so something shown again and again gives way to the
    # rest even when it is the most popular. 0 turns it off.
    fatigue: float = 0.0
    # In a sample, each pick of a group counts as this much more exposure for the group's other members, so a list
    # does not fill with one channel's videos however popular they are. Rule-scored activities only.
    group_exposure: float = 0.0

    def __post_init__(self) -> None:
        _unit("slice_share", self.slice_share)
        _unit("desirability_prior", self.desirability_prior)
        if self.shortlist is not None and self.shortlist < 1:
            raise ValueError("shortlist must be at least 1")
        if not (math.isfinite(self.temperature) and self.temperature >= 0):
            raise ValueError("temperature must be finite and not negative")
        if not (math.isfinite(self.fatigue) and self.fatigue >= 0):
            raise ValueError("fatigue must be finite and not negative")
        if not (math.isfinite(self.group_exposure) and self.group_exposure >= 0):
            raise ValueError("group_exposure must be finite and not negative")
        if not all(math.isfinite(w) and w >= 0 for w in (self.desirability_weight, self.cost_weight)):
            raise ValueError("weights must be finite and not negative")


@dataclass(frozen=True)
class Considered:
    """One candidate as the decision saw it, offered or not."""

    id: str
    set_aside: str | None  # the rule that removed it; None: eligible
    score: float | None  # None when set aside, a rest option, or chosen in fixed order
    accept: float | None  # the predictions are left out in fixed order, which uses no profile of the person
    fulfilment: float | None
    desirability: float | None
    cost: float | None
    order: float
    rest: bool
    features: Mapping[str, Any]
    group: str | None = None
    # The chance this activity was among those offered, given the candidates (for a single pick, of being the one; for
    # a sample, of being the first): the whole distribution, so a later policy can be compared with what was done.
    # None when it could not be offered.
    chance: float | None = None
    exposure: float | None = None  # after `chance`, so a positional call keeps its meaning
    # Scored by the app's own `utility`: a replay takes the logged score, not the rule. None on a record from before
    # this was kept, which replays by its logged score as it always did.
    own: bool | None = None


@dataclass(frozen=True)
class Offered:
    activity: str
    position: int
    # The chance this activity was among those offered, given the candidates. For a sample, its chance at its own step,
    # given the picks before it (the chance of the whole list is the product of these).
    propensity: float


@dataclass(frozen=True)
class Decision:
    """What was considered and offered, and enough to make it again. It is not evidence that anything was seen."""

    id: str
    person: str
    surface: str
    at: float  # epoch seconds
    mode: Mode
    presentation: Presentation
    method: Method
    size: int  # how many were asked for
    preset: Preset
    snapshot: str | None  # the version of the models and plans the predictions came from
    candidates: tuple[Considered, ...]
    offered: tuple[Offered, ...]
    rest: tuple[str, ...]  # rest options to show beside them, neutrally

    def to_json(self) -> str:
        return json.dumps(asdict(self), allow_nan=False, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Decision:
        d = cast("dict[str, Any]", json.loads(text))
        d["preset"] = Preset(**d["preset"])
        d["candidates"] = tuple(Considered(**c) for c in d["candidates"])
        d["offered"] = tuple(Offered(**o) for o in d["offered"])
        d["rest"] = tuple(d["rest"])
        return cls(**d)
