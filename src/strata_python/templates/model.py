"""Shared envelope, `Generator` protocol, registry, and verification shapes for DB-backed round templates.

Keeps Python code in code (`Generator`s and pure `Verdict` checkers) and round data in validated, immutable
`RoundTemplate` revisions. Pure Pydantic + standard library; database storage lives in `strata_python.templates.store`
(needs the `[db]` extra)."""

from __future__ import annotations

import builtins
import hashlib
import json
import random
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.contracts import ApiModel
from strata_python.exercises import Verdict

SCHEMA_VERSION = 1
ROLES = ("practice", "transfer", "placement", "diagnostic")
SKILL_ROLES = ("primary", "secondary", "confound")
SCORING_MODES = ("option_match", "arrangement_match", "verifier_check", "capture_only", "rubric")
SCAFFOLDING_STAGES = ("worked_example", "supported", "independent", "stretch")
STATUSES = ("draft", "reviewed", "trial", "live", "retired")
AUTHORS = ("human", "strata-agent", "migration")

TemplateRole = Literal["practice", "transfer", "placement", "diagnostic"]
SkillRole = Literal["primary", "secondary", "confound"]
ScoringMode = Literal["option_match", "arrangement_match", "verifier_check", "capture_only", "rubric"]
ScaffoldingStage = Literal["worked_example", "supported", "independent", "stretch"]
TemplateStatus = Literal["draft", "reviewed", "trial", "live", "retired"]
TemplateAuthor = Literal["human", "strata-agent", "migration"]
VerifyMode = Literal["draft", "publish"]
IssueSeverity = Literal["error", "warning"]
IssueStage = Literal["schema", "generator", "references", "sweep", "distribution", "assets"]
Text = str | dict[str, str]
CLOCK_NUMBERS = ("all", "quarters", "none")
CLOCK_FACES = (
    "teaching",
    "railway",
    "classic",
    "bauhaus",
    "aviator",
    "modern",
    "minimal",
    "segments",
    "flip",
    "plain",
)
ClockNumbers = Literal["all", "quarters", "none"]
ClockFace = Literal[
    "teaching", "railway", "classic", "bauhaus", "aviator", "modern", "minimal", "segments", "flip", "plain"
]
RAW_ICON_PREFIXES = ("noto:", "lucide:")
FORBIDDEN_PHRASES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{1,2}[- ]years?[- ]old\b", re.IGNORECASE),
    re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten)[- ]years?[- ]old\b", re.IGNORECASE),
    re.compile(r"\bdate of birth\b|\bbirthday\b|\bdob\s*[:=]", re.IGNORECASE),
)


def canonical_model_hash(model: BaseModel) -> str:
    """SHA-256 hex digest of the canonical JSON representation of a Pydantic model."""
    payload = model.model_dump(mode="json")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _empty_dict() -> dict[str, Any]:
    return {}


def _empty_int_dict() -> dict[str, int]:
    return {}


def _empty_str_dict() -> dict[str, str]:
    return {}


def _empty_pins() -> dict[str, tuple[str, ...]]:
    return {}


def _empty_frozenset() -> frozenset[str]:
    return frozenset()


def _empty_scales() -> dict[str, frozenset[str]]:
    return {}


def _empty_steps() -> list[StepStats]:
    return []


def _empty_issues() -> list[VerificationIssue]:
    return []


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmptyModel(_Frozen):
    """Default model for generators with no `data` or `extensions` payload."""


class IconRef(_Frozen):
    picture: str = Field(min_length=1)
    look: str | None = None


class SkillLink(_Frozen):
    skill: str = Field(min_length=1)
    role: SkillRole


class ScaleBinding(_Frozen):
    scale: str = Field(min_length=1)
    param: str = Field(min_length=1)


class CurriculumSpec(_Frozen):
    skills: tuple[SkillLink, ...] = ()
    dynamic_skills: bool = False
    scales: tuple[ScaleBinding, ...] = ()
    misconceptions: tuple[str, ...] = ()
    transfer_for: tuple[str, ...] = ()


class StimulusSpec(_Frozen):
    stage: str = "none"
    exposure: float | None = None
    lead_staging: bool = False
    prompt_modality: str = "spoken_and_text"


class MechanicsSpec(_Frozen):
    stimulus: StimulusSpec
    interaction: str = Field(min_length=1)
    scoring: ScoringMode
    option_renderer: str | None = None


class InputBinding(_Frozen):
    source: str = Field(min_length=1)
    picture: str | None = None
    look: str | None = None
    filter: dict[str, Any] = Field(default_factory=_empty_dict)


class GeneratorSpec(_Frozen):
    ref: str = Field(min_length=1)
    version: int = Field(ge=1)
    params: dict[str, Any] = Field(default_factory=_empty_dict)
    data: dict[str, Any] = Field(default_factory=_empty_dict)


class Wording(_Frozen):
    prompt: Text = ""
    say: Text = ""
    lead: tuple[str, ...] | dict[str, tuple[str, ...]] = ()
    hear: Text = ""
    success: Text = ""
    wrong: Text = ""
    reveal: Text = ""


class StepAids(_Frozen):
    read_aloud: bool = False
    say_on_hover: bool = False
    hide_cue: bool = False
    worked_example: bool = False


class Step(_Frozen):
    label: str = Field(min_length=1)
    scaffolding: ScaffoldingStage
    choices: int | None = Field(default=None, ge=2)
    aids: StepAids = Field(default_factory=StepAids)
    params: dict[str, Any] = Field(default_factory=_empty_dict)
    traps: tuple[str, ...] = ()


class ManualChoices(_Frozen):
    min: int = Field(ge=2)
    max: int = Field(ge=2)

    @model_validator(mode="after")
    def _check_bounds(self) -> ManualChoices:
        if self.min > self.max:
            raise ValueError(f"manual_choices.min ({self.min}) must be <= max ({self.max}).")
        return self


class SchedulingSpec(_Frozen):
    band_override: str | None = None
    wait_on_skills: tuple[str, ...] = ()
    requires_audio_clips: bool = False
    manual_choices: ManualChoices | None = None


class RoundTemplate(_Frozen):
    """Universal validated envelope for a versioned round template."""

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=120)
    role: TemplateRole
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    icon: IconRef
    area: str = Field(min_length=1)
    curriculum: CurriculumSpec
    mechanics: MechanicsSpec
    inputs: dict[str, InputBinding]
    generator: GeneratorSpec
    wording: Wording
    steps: tuple[Step, ...] = Field(min_length=1)
    scheduling: SchedulingSpec = Field(default_factory=SchedulingSpec)
    extensions: dict[str, Any] = Field(default_factory=_empty_dict)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class BuiltClock:
    """Learner-facing clock face configuration attached directly to a `BuiltOption` tile."""

    hours: int
    minutes: int
    numbers: ClockNumbers = "all"
    face: ClockFace = "teaching"
    hour12: bool = True
    period: bool = False
    minute_numbers: bool = False
    digits: bool = False
    step: int | None = None

    def __post_init__(self) -> None:
        if not _is_strict_int(self.hours) or not 0 <= self.hours <= 23:
            raise ValueError(f"clock.hours must be an int in 0..23, got {self.hours!r}.")
        if not _is_strict_int(self.minutes) or not 0 <= self.minutes <= 59:
            raise ValueError(f"clock.minutes must be an int in 0..59, got {self.minutes!r}.")
        if self.numbers not in CLOCK_NUMBERS:
            raise ValueError(f"clock.numbers must be one of {', '.join(CLOCK_NUMBERS)}, got {self.numbers!r}.")
        if self.face not in CLOCK_FACES:
            raise ValueError(f"clock.face must be one of {', '.join(CLOCK_FACES)}, got {self.face!r}.")
        if self.step is not None and (not _is_strict_int(self.step) or not 1 <= self.step <= 30):
            raise ValueError(f"clock.step must be None or an int in 1..30, got {self.step!r}.")


@dataclass(frozen=True)
class BuiltOption:
    id: str
    label: str = ""
    word: str = ""
    picture: str | None = None
    correct: bool = False
    feedback: str = ""
    distractor: str | None = None
    reveal: str | None = None
    clock: BuiltClock | None = None


@dataclass(frozen=True)
class BuiltPiece:
    id: str
    label: str = ""
    word: str = ""
    picture: str | None = None


@dataclass(frozen=True)
class BuiltPlace:
    id: str
    label: str = ""
    word: str = ""
    picture: str | None = None
    takes: tuple[str, ...] = ()
    holds: int | None = None


@dataclass(frozen=True)
class BuiltRound:
    """One generated round instance plus its server-only key and stimulus payload."""

    prompt: str
    say: str = ""
    lead: tuple[str, ...] = ()
    hear: str = ""
    pictures: tuple[str, ...] = ()
    options: tuple[BuiltOption, ...] = ()
    pieces: tuple[BuiltPiece, ...] = ()
    places: tuple[BuiltPlace, ...] = ()
    answer: str | None = None
    done_feedback: str = ""
    key: dict[str, Any] = field(default_factory=_empty_dict)
    stimulus: dict[str, Any] = field(default_factory=_empty_dict)
    target_word: str | None = None
    trap: str | None = None


@dataclass(frozen=True)
class TrapResponse:
    """A sample wrong response expected to return a specific misconception `Verdict.reason`."""

    response: Mapping[str, Any]
    misconception: str


class ItemFeedback(NamedTuple):
    """Per-slot or per-statement marks and sentences for a board (`item_statuses`, `item_messages`). A generator
    offers them by defining `item_feedback(key, response)`."""

    statuses: tuple[str | None, ...]
    messages: tuple[str | None, ...]


@dataclass(frozen=True)
class SampleResponses:
    """Known valid, invalid and trap responses used to prove a generator's `check()` contract."""

    valid: tuple[Mapping[str, Any], ...] = ()
    invalid: tuple[Mapping[str, Any], ...] = ()
    traps: tuple[TrapResponse, ...] = ()
    # Responses that are deliberately not marked (open, personal or unscored): `check` must say so, never right or wrong.
    neutral: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class EtchAsset:
    name: str
    look: str = ""
    svg_sha256: str = ""
    # Region-ID tuples from the original context remain valid. Pinned snapshots use complete dictionaries; an older
    # stored `{id: region}` object is accepted too, so replay does not force a data migration.
    regions: tuple[str | Mapping[str, Any], ...] | Mapping[str, Mapping[str, Any]] = ()

    @property
    def region_ids(self) -> tuple[str, ...]:
        """Stable IDs for callers that only need selection targets, irrespective of the stored region shape."""
        if isinstance(self.regions, Mapping):
            return tuple(self.regions)
        return tuple(r if isinstance(r, str) else str(r["id"]) for r in self.regions)

    def region(self, region_id: str) -> Mapping[str, Any] | None:
        """Return a full region where one was pinned; legacy ID-only entries deliberately have no invented geometry."""
        if isinstance(self.regions, Mapping):
            return self.regions.get(region_id)
        for region in self.regions:
            if not isinstance(region, str) and region.get("id") == region_id:
                return region
        return None


@dataclass(frozen=True)
class WordEntry:
    id: str
    word: str
    aliases: tuple[str, ...] = ()
    related_confusables: tuple[str, ...] = ()
    category: str = ""
    picture_ref: str = ""
    tier: int = 0


@dataclass(frozen=True)
class VerificationContext:
    """Pinned snapshot references supplied to `verify_template` and `Generator.generate`."""

    curriculum_skills: frozenset[str] = field(default_factory=_empty_frozenset)
    curriculum_misconceptions: frozenset[str] = field(default_factory=_empty_frozenset)
    curriculum_scales: Mapping[str, frozenset[str]] = field(default_factory=_empty_scales)
    input_sources: frozenset[str] = field(default_factory=_empty_frozenset)
    etch_assets: Mapping[str, EtchAsset] | None = None
    wordlists: Mapping[str, Mapping[str, WordEntry]] | None = None
    available_clips: frozenset[str] | None = None
    snapshots: Mapping[str, str] = field(default_factory=_empty_str_dict)
    # `snapshots` keeps one version per source for existing consumers. This retains every pin when contexts compose.
    snapshot_pins: Mapping[str, tuple[str, ...]] = field(default_factory=_empty_pins)


def all_snapshot_pins(ctx: VerificationContext) -> dict[str, tuple[str, ...]]:
    """Retain legacy single-source pins and the complete multi-pin set in one deterministic report mapping."""
    pins: dict[str, tuple[str, ...]] = {}
    for source in sorted(set(ctx.snapshots) | set(ctx.snapshot_pins)):
        versions = set(ctx.snapshot_pins.get(source, ()))
        version = ctx.snapshots.get(source)
        if version is not None:
            versions.add(version)
        pins[source] = tuple(sorted(versions))
    return pins


class VerificationIssue(ApiModel):
    code: str
    severity: IssueSeverity
    stage: IssueStage
    path: str
    step: int | None = None
    seed: int | None = None
    message: str
    hint: str = ""


class StepStats(ApiModel):
    step: int
    seeds_run: int
    distinct_answers: int
    expected_cardinality: int | None = None
    most_common_share: float = 0.0
    slot_max_share: float | None = None
    trap_hits: dict[str, int] = Field(default_factory=_empty_int_dict)


class VerificationReport(ApiModel):
    ok: bool
    mode: VerifyMode
    template_id: str | None = None
    content_hash: str | None = None
    snapshots: dict[str, str] = Field(default_factory=_empty_str_dict)
    snapshot_pins: dict[str, tuple[str, ...]] = Field(default_factory=_empty_pins)
    duration_ms: int = 0
    steps: list[StepStats] = Field(default_factory=_empty_steps)
    issues: list[VerificationIssue] = Field(default_factory=_empty_issues)


@runtime_checkable
class Generator(Protocol):
    """Contract every registered Python round generator implements."""

    ref: str
    version: int

    @property
    def ParamsModel(self) -> type[BaseModel]: ...

    @property
    def DataModel(self) -> type[BaseModel]: ...

    @property
    def ExtensionsModel(self) -> type[BaseModel]: ...

    @property
    def allowed_mechanics(self) -> Collection[str]: ...

    @property
    def allowed_scoring(self) -> Collection[str]: ...

    def placeholders(self, params: BaseModel, data: BaseModel) -> frozenset[str]: ...

    def generate(
        self,
        ctx: VerificationContext,
        params: BaseModel,
        data: BaseModel,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound: ...

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict: ...


class GeneratorRegistry:
    """Registry of `(ref, version)` generators, plus JSON-Schema discovery for authoring agents."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, int], Generator] = {}

    def register(self, generator: Generator) -> None:
        key = (generator.ref, generator.version)
        if key in self._items:
            raise ValueError(f"Generator {generator.ref}@{generator.version} is already registered.")
        self._items[key] = generator

    def get(self, ref: str, version: int) -> Generator:
        key = (ref, version)
        if key not in self._items:
            raise KeyError(f"Unknown generator {ref}@{version}.")
        return self._items[key]

    def list(self) -> builtins.list[Generator]:
        return [self._items[k] for k in sorted(self._items)]

    def capabilities(self) -> builtins.list[dict[str, Any]]:
        out: builtins.list[dict[str, Any]] = []
        for gen in self.list():
            out.append(
                {
                    "ref": gen.ref,
                    "version": gen.version,
                    "allowed_mechanics": sorted(gen.allowed_mechanics),
                    "allowed_scoring": sorted(gen.allowed_scoring),
                    "params_schema": gen.ParamsModel.model_json_schema(),
                    "data_schema": gen.DataModel.model_json_schema(),
                    "extensions_schema": gen.ExtensionsModel.model_json_schema(),
                }
            )
        return out
