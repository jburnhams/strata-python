"""Runtime DB-backed template loading, candidate keying, round building, and answer checking.

Pure Pydantic + standard library at import time (`TemplateStore` and `StoredVersion` are type-only imports so callers
without the `[db]` extra stay lightweight). Apps supply their `GeneratorRegistry`, `VerificationContext`, and optional
fallback catalog."""

from __future__ import annotations

import random
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, Field

from strata_python.contracts import ApiModel
from strata_python.exercises import Verdict
from strata_python.templates.model import (
    BuiltRound,
    GeneratorRegistry,
    ItemFeedback,
    RoundTemplate,
    SkillLink,
    Step,
    TemplateRole,
    TemplateStatus,
    VerificationContext,
)
from strata_python.templates.verify import content_hash as template_content_hash
from strata_python.templates.verify import strip_answer

if TYPE_CHECKING:
    from strata_python.templates.store import StoredVersion, TemplateStore

KEY_SEP = ":"
DEFAULT_SEED_LIMIT = 2**32
DEFAULT_MIN_CHOICES = 2
DEFAULT_MAX_CHOICES = 12


def _empty_str_list() -> list[str]:
    return []


def _empty_dict() -> dict[str, Any]:
    return {}


def _empty_options() -> list[TemplateOptionOut]:
    return []


def _empty_pieces() -> list[TemplatePieceOut]:
    return []


def _empty_places() -> list[TemplatePlaceOut]:
    return []


def candidate_key(template_id: str, target_skill: str | None = None, *, dynamic: bool = False) -> str:
    """Return the engine candidate and stair key for `(template_id, target_skill)`.

    Collapses to `template_id` when `dynamic` is False or no `target_skill` is supplied."""
    if dynamic and target_skill:
        return f"{template_id}{KEY_SEP}{target_skill}"
    return template_id


def split_candidate_key(key: str) -> tuple[str, str | None]:
    """Split a candidate key into `(template_id, target_skill)` on the first separator."""
    if KEY_SEP in key:
        tid, skill = key.split(KEY_SEP, 1)
        return tid, skill
    return key, None


@dataclass(frozen=True, slots=True)
class RuntimeTemplate:
    """App-agnostic metadata view of a DB-backed `RoundTemplate` revision."""

    id: str
    version: int
    status: TemplateStatus
    spec: RoundTemplate
    content_hash: str
    snapshots: dict[str, str]
    target_skill: str | None = None
    key: str = ""
    primary_skill: str = ""
    skills: tuple[str, ...] = ()
    roles: tuple[tuple[str, str], ...] = ()
    transfer_for: tuple[str, ...] = ()
    wait_on_skills: tuple[str, ...] = ()
    steps_count: int = 0

    def __post_init__(self) -> None:
        curr = self.spec.curriculum
        spec_links = curr.skills
        if self.target_skill is not None:
            primary = self.target_skill
            rest_skills = tuple(s.skill for s in spec_links if s.skill != self.target_skill)
            skills = (primary, *rest_skills)
            rest_roles = tuple((s.skill, s.role) for s in spec_links if s.skill != self.target_skill)
            roles: tuple[tuple[str, str], ...] = ((primary, "primary"), *rest_roles)
        elif spec_links:
            primary = next((link.skill for link in spec_links if link.role == "primary"), spec_links[0].skill)
            skills = tuple(s.skill for s in spec_links)
            roles = tuple((s.skill, s.role) for s in spec_links)
        else:
            primary = ""
            skills = ()
            roles = ()
        object.__setattr__(self, "key", candidate_key(self.id, self.target_skill, dynamic=curr.dynamic_skills))
        object.__setattr__(self, "primary_skill", primary)
        object.__setattr__(self, "skills", skills)
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "transfer_for", curr.transfer_for)
        object.__setattr__(self, "wait_on_skills", self.spec.scheduling.wait_on_skills)
        object.__setattr__(self, "steps_count", len(self.spec.steps))

    @property
    def role(self) -> TemplateRole:
        return self.spec.role

    @property
    def title(self) -> str:
        return self.spec.title

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def icon_picture(self) -> str:
        return self.spec.icon.picture

    @property
    def area(self) -> str:
        return self.spec.area

    @property
    def band_override(self) -> str | None:
        return self.spec.scheduling.band_override

    @property
    def requires_audio_clips(self) -> bool:
        return self.spec.scheduling.requires_audio_clips

    @property
    def dynamic_skills(self) -> bool:
        return self.spec.curriculum.dynamic_skills

    @property
    def interaction(self) -> str:
        return self.spec.mechanics.interaction

    @property
    def scoring(self) -> str:
        return self.spec.mechanics.scoring

    @property
    def option_renderer(self) -> str | None:
        return self.spec.mechanics.option_renderer

    def step_choices(self, level: int | None, fallback: int) -> int:
        if level is not None and 0 <= level < self.steps_count:
            ch = self.spec.steps[level].choices
            if ch is not None:
                return ch
        return fallback

    def step_label(self, level: int | None) -> str:
        if level is not None and 0 <= level < self.steps_count:
            return self.spec.steps[level].label
        return ""


def snapshots_from_version(stored: StoredVersion, fallback: Mapping[str, str]) -> dict[str, str]:
    """Return pinned snapshot hashes stored inside `review_summary['snapshots']`, falling back to `fallback`."""
    summary = stored.review_summary
    if isinstance(summary, Mapping):
        raw = summary.get("snapshots")
        if isinstance(raw, Mapping):
            return {str(k): str(v) for k, v in cast("Mapping[Any, Any]", raw).items()}
    return dict(fallback)


def has_db_templates(store: TemplateStore) -> bool:
    """Return True when `store` holds at least one template row."""
    return bool(store.list_templates())


def templates_from_specs(
    specs: Sequence[RoundTemplate],
    *,
    status: TemplateStatus = "live",
    version: int = 1,
    snapshots: Mapping[str, str] | None = None,
) -> dict[str, RuntimeTemplate]:
    """Build a sorted `RuntimeTemplate` dict from validated `RoundTemplate` specs."""
    snap = dict(snapshots or {})
    out: dict[str, RuntimeTemplate] = {}
    for spec in specs:
        out[spec.id] = RuntimeTemplate(
            id=spec.id,
            version=version,
            status=status,
            spec=spec,
            content_hash=template_content_hash(spec),
            snapshots=dict(snap),
        )
    return dict(sorted(out.items()))


def load_runtime_templates(
    store: TemplateStore | None,
    *,
    snapshots: Mapping[str, str] | None = None,
    fallback: Mapping[str, RuntimeTemplate] | None = None,
    include_drafts: bool = True,
    include_retired: bool = False,
) -> dict[str, RuntimeTemplate]:
    """Load DB templates (`live_version` for live rows, `latest_version` otherwise).

    Returns `fallback` (or `{}`) only when `store` is None or holds zero rows; once any row exists in `store`, the DB
    catalog is authoritative and drafts are never auto-promoted."""
    if store is None:
        return {} if fallback is None else dict(fallback)
    rows = store.list_templates()
    if not rows:
        return {} if fallback is None else dict(fallback)
    snap_fallback = snapshots or {}
    out: dict[str, RuntimeTemplate] = {}
    for row in sorted(rows, key=lambda r: r.id):
        if row.status == "retired":
            if not include_retired:
                continue
            ver_num = row.live_version if row.live_version is not None else row.latest_version
        elif row.status == "live" and row.live_version is not None:
            ver_num = row.live_version
        elif include_drafts:
            ver_num = row.latest_version
        else:
            continue
        stored = store.get_version(row.id, ver_num)
        if stored is None:
            continue
        out[row.id] = RuntimeTemplate(
            id=row.id,
            version=stored.version,
            status=row.status,
            spec=stored.spec,
            content_hash=stored.content_hash,
            snapshots=snapshots_from_version(stored, snap_fallback),
        )
    return out


def expand_candidates(catalog: Mapping[str, RuntimeTemplate]) -> list[RuntimeTemplate]:
    """Expand dynamic-skill templates into one `RuntimeTemplate` per `(template_id, target_skill)` candidate."""
    out: list[RuntimeTemplate] = []
    for tpl in catalog.values():
        if tpl.dynamic_skills and len(tpl.spec.curriculum.skills) > 1:
            for link in tpl.spec.curriculum.skills:
                out.append(
                    RuntimeTemplate(
                        id=tpl.id,
                        version=tpl.version,
                        status=tpl.status,
                        spec=tpl.spec,
                        content_hash=tpl.content_hash,
                        snapshots=dict(tpl.snapshots),
                        target_skill=link.skill,
                    )
                )
        else:
            out.append(tpl)
    return out


@dataclass(frozen=True)
class BuiltTemplateRound:
    """One round generated from a `RoundTemplate` revision and pinned snapshot context."""

    template_id: str
    template_version: int
    content_hash: str
    spec: RoundTemplate
    built: BuiltRound
    level: int | None
    choices: int
    seed: int
    snapshots: dict[str, str]


class TemplateOptionOut(ApiModel):
    id: str
    label: str
    word: str
    picture: str | None = None
    correct: bool
    feedback: str = ""
    distractor: str | None = None
    reveal: str | None = None
    caption: str = ""
    clock: dict[str, Any] | None = None
    fraction: dict[str, Any] | None = None
    drawing: dict[str, Any] | None = None


class TemplatePieceOut(ApiModel):
    id: str
    label: str
    word: str
    picture: str | None = None
    caption: str = ""
    drawing: dict[str, Any] | None = None


class TemplatePlaceOut(ApiModel):
    id: str
    label: str
    word: str
    picture: str | None = None
    takes: list[str]
    holds: int = 1


class TemplateRoundOut(ApiModel):
    """Learner-facing round built directly from a DB-backed `RoundTemplate`."""

    template_id: str
    template_version: int
    content_hash: str
    snapshots: dict[str, str]
    seed: int
    level: int | None
    choices: int
    scoring: str
    interaction: str
    option_renderer: str | None = None
    skills: list[SkillLink]
    prompt: str
    say: str
    lead: list[str] = Field(default_factory=_empty_str_list)
    hear: str = ""
    pictures: list[str] = Field(default_factory=_empty_str_list)
    options: list[TemplateOptionOut] = Field(default_factory=_empty_options)
    answer: str | None = None
    pieces: list[TemplatePieceOut] = Field(default_factory=_empty_pieces)
    places: list[TemplatePlaceOut] = Field(default_factory=_empty_places)
    done_feedback: str = ""
    stimulus: dict[str, Any] = Field(default_factory=_empty_dict)
    read_aloud: bool = False
    say_on_hover: bool = False
    tries: int | None = None


def _empty_blind_options() -> list[BlindTemplateOptionOut]:
    return []


def _empty_blind_places() -> list[BlindTemplatePlaceOut]:
    return []


class BlindTemplateOptionOut(ApiModel):
    """Learner-facing option view with correctness and feedback stripped."""

    id: str
    label: str
    word: str
    picture: str | None = None
    caption: str = ""
    clock: dict[str, Any] | None = None
    fraction: dict[str, Any] | None = None
    drawing: dict[str, Any] | None = None


class BlindTemplatePlaceOut(ApiModel):
    """Learner-facing drop-zone view with accepted piece rules stripped."""

    id: str
    label: str
    word: str
    picture: str | None = None


class BlindTemplateRoundOut(ApiModel):
    """Learner-facing round view with answer key, option correctness, place rules, and done feedback stripped."""

    template_id: str
    template_version: int
    content_hash: str
    snapshots: dict[str, str]
    seed: int
    level: int | None
    choices: int
    scoring: str
    interaction: str
    option_renderer: str | None = None
    skills: list[SkillLink]
    prompt: str
    say: str
    lead: list[str] = Field(default_factory=_empty_str_list)
    hear: str = ""
    pictures: list[str] = Field(default_factory=_empty_str_list)
    options: list[BlindTemplateOptionOut] = Field(default_factory=_empty_blind_options)
    pieces: list[TemplatePieceOut] = Field(default_factory=_empty_pieces)
    places: list[BlindTemplatePlaceOut] = Field(default_factory=_empty_blind_places)
    stimulus: dict[str, Any] = Field(default_factory=_empty_dict)
    read_aloud: bool = False
    say_on_hover: bool = False
    tries: int | None = None


class TemplateCheckIn(BaseModel):
    version: int | None = Field(default=None, ge=1)
    level: int | None = Field(default=None, ge=0)
    choices: int | None = None
    seed: int
    response: dict[str, Any]


class TemplateCheckOut(ApiModel):
    correct: bool
    score: float
    reason: str | None = None
    # Per slot or statement, from a generator that offers `item_feedback`.
    item_statuses: list[str | None] | None = None
    item_messages: list[str | None] | None = None


@dataclass(frozen=True)
class ItemVerdict(Verdict):
    """A verdict that also carries a generator's `ItemFeedback`."""

    items: ItemFeedback | None = None


def resolve_template_spec(
    store: TemplateStore | None,
    template_id: str,
    version: int | None = None,
    *,
    include_draft: bool = True,
    snapshots: Mapping[str, str] | None = None,
    fallback: Mapping[str, RuntimeTemplate] | None = None,
) -> tuple[RoundTemplate, int, str, TemplateStatus, dict[str, str]]:
    """Resolve `(spec, version, content_hash, status, snapshots)` from `store` or an optional `fallback` catalog."""
    if store is not None:
        row = store.get_template(template_id)
        if row is not None:
            if row.status == "retired" and not include_draft:
                raise KeyError(f"Template {template_id!r} is retired.")
            target = (
                version
                if version is not None
                else (row.live_version if row.status == "live" and row.live_version is not None else row.latest_version)
            )
            if not include_draft and row.status != "live" and version is None:
                raise KeyError(f"Template {template_id!r} has no live version.")
            stored = store.get_version(template_id, target)
            if stored is None:
                raise KeyError(f"No version {target} for template {template_id!r}.")
            return (
                stored.spec,
                stored.version,
                stored.content_hash,
                row.status,
                snapshots_from_version(stored, snapshots or {}),
            )
    if fallback is not None:
        fb = fallback.get(template_id)
        if fb is not None and (version is None or version == fb.version):
            return fb.spec, fb.version, fb.content_hash, fb.status, dict(fb.snapshots)
    raise KeyError(f"Unknown template {template_id!r}.")


def _effective_step(
    spec: RoundTemplate,
    level: int | None,
    choices: int | None,
    *,
    min_choices: int,
) -> tuple[Step, int]:
    if level is not None:
        if not 0 <= level < len(spec.steps):
            raise ValueError(f"Step {level} is out of range for {spec.id} (0..{len(spec.steps) - 1}).")
        step = spec.steps[level]
        return step, step.choices or min_choices
    base = spec.steps[0]
    effective_choices = choices or base.choices or min_choices
    if choices is not None and base.choices is not None:
        return base.model_copy(update={"choices": choices}), effective_choices
    return base, effective_choices


def validate_round_bounds(
    *,
    choices: int | None = None,
    seed: int | None = None,
    min_choices: int = DEFAULT_MIN_CHOICES,
    max_choices: int = DEFAULT_MAX_CHOICES,
    seed_limit: int = DEFAULT_SEED_LIMIT,
) -> None:
    """Validate optional `choices` and `seed` against one shared set of bounds across `/round` and `/check`."""
    if choices is not None and not min_choices <= choices <= max_choices:
        raise ValueError(f"choices must be between {min_choices} and {max_choices}, got {choices}.")
    if seed is not None and not 0 <= seed < seed_limit:
        raise ValueError(f"seed must be in [0, {seed_limit}), got {seed}.")


def build_template_round(
    store: TemplateStore | None,
    registry: GeneratorRegistry,
    ctx: VerificationContext,
    template_id: str,
    *,
    version: int | None = None,
    level: int | None = None,
    choices: int | None = None,
    seed: int | None = None,
    seed_limit: int = DEFAULT_SEED_LIMIT,
    min_choices: int = DEFAULT_MIN_CHOICES,
    max_choices: int = DEFAULT_MAX_CHOICES,
    include_draft: bool = True,
    spec_override: RoundTemplate | None = None,
    fallback: Mapping[str, RuntimeTemplate] | None = None,
) -> BuiltTemplateRound:
    """Build one round deterministically from a DB template (or `spec_override`) and pinned snapshot context."""
    validate_round_bounds(
        choices=choices,
        seed=seed,
        min_choices=min_choices,
        max_choices=max_choices,
        seed_limit=seed_limit,
    )
    if level is not None and choices is not None:
        raise ValueError("A step of difficulty sets the number of choices: send level or choices, not both.")
    if spec_override is not None:
        spec = spec_override
        ver = version or 1
        digest = template_content_hash(spec)
        snapshots = dict(ctx.snapshots)
    else:
        spec, ver, digest, _status, snapshots = resolve_template_spec(
            store,
            template_id,
            version,
            include_draft=include_draft,
            snapshots=ctx.snapshots,
            fallback=fallback,
        )
    step, eff_choices = _effective_step(spec, level, choices, min_choices=min_choices)
    chosen_seed = random.SystemRandom().randrange(seed_limit) if seed is None else seed
    gen = registry.get(spec.generator.ref, spec.generator.version)
    merged_params = {**spec.generator.params, **step.params}
    if level is None and choices is not None and "choices" in gen.ParamsModel.model_fields:
        merged_params["choices"] = choices
    params = gen.ParamsModel.model_validate(merged_params)
    data = gen.DataModel.model_validate(spec.generator.data)
    built = gen.generate(ctx, params, data, spec.wording, step, random.Random(chosen_seed))  # noqa: S311
    return BuiltTemplateRound(
        template_id=spec.id,
        template_version=ver,
        content_hash=digest,
        spec=spec,
        built=built,
        level=level,
        choices=eff_choices,
        seed=chosen_seed,
        snapshots=snapshots,
    )


def check_template_response(
    store: TemplateStore | None,
    registry: GeneratorRegistry,
    ctx: VerificationContext,
    template_id: str,
    *,
    version: int | None = None,
    level: int | None = None,
    choices: int | None = None,
    seed: int,
    response: Mapping[str, Any],
    seed_limit: int = DEFAULT_SEED_LIMIT,
    min_choices: int = DEFAULT_MIN_CHOICES,
    max_choices: int = DEFAULT_MAX_CHOICES,
    include_draft: bool = True,
    fallback: Mapping[str, RuntimeTemplate] | None = None,
) -> Verdict:
    """Rebuild a template round deterministically and judge `response` via its `Generator.check`."""
    built_round = build_template_round(
        store,
        registry,
        ctx,
        template_id,
        version=version,
        level=level,
        choices=choices,
        seed=seed,
        seed_limit=seed_limit,
        min_choices=min_choices,
        max_choices=max_choices,
        include_draft=include_draft,
        fallback=fallback,
    )
    gen = registry.get(built_round.spec.generator.ref, built_round.spec.generator.version)
    verdict = gen.check(built_round.built.key, response)
    feedback = getattr(gen, "item_feedback", None)
    if feedback is None:
        return verdict
    return ItemVerdict(verdict.correct, verdict.score, verdict.reason, feedback(built_round.built.key, response))


def _strip_stimulus(
    stimulus: Mapping[str, Any],
    strip_stimulus_keys: Collection[str],
) -> dict[str, Any]:
    stim_copy = dict(stimulus)
    mixer = stim_copy.get("mixer")
    if isinstance(mixer, dict):
        # Never leak mixer answer maps before checking; clients check via `/check`.
        stim_copy["mixer"] = {k: v for k, v in cast("dict[str, Any]", mixer).items() if k != "mixes"}
    for key in strip_stimulus_keys:
        stim_copy.pop(key, None)
    return stim_copy


def blind_built_round(
    built: BuiltRound,
    *,
    strip_stimulus_keys: Collection[str] = ("round",),
) -> dict[str, Any]:
    """Return a blind learner-facing view with answer keys, nested `mixer.mixes`, and extra stimulus keys stripped."""
    data = strip_answer(built)
    stim = data.get("stimulus")
    if isinstance(stim, Mapping):
        data["stimulus"] = _strip_stimulus(cast("Mapping[str, Any]", stim), strip_stimulus_keys)
    return data


def built_round_to_key(b: BuiltTemplateRound) -> dict[str, Any]:
    """Return the review-kit key payload for a `BuiltTemplateRound`."""
    built = b.built
    if b.spec.mechanics.scoring == "option_match":
        return {
            "kind": "choose",
            "scoring": b.spec.mechanics.scoring,
            "answer": built.answer,
            "options": [
                {
                    "id": o.id,
                    "correct": o.correct,
                    "feedback": o.feedback,
                    "distractor": o.distractor or "",
                    "reveal": o.reveal or "",
                }
                for o in built.options
            ],
            "done_feedback": built.done_feedback,
        }
    if b.spec.mechanics.scoring == "arrangement_match":
        return {
            "kind": "place",
            "scoring": b.spec.mechanics.scoring,
            "places": [{"id": p.id, "word": p.word, "takes": list(p.takes), "holds": p.holds} for p in built.places],
            "done_feedback": built.done_feedback,
        }
    return {
        "kind": b.spec.mechanics.scoring,
        "scoring": b.spec.mechanics.scoring,
        "answer": built.answer,
        "key": dict(built.key),
        "done_feedback": built.done_feedback,
    }


def _dict_mapping(stim: Mapping[str, Any], key: str) -> Mapping[str, dict[str, Any]]:
    raw = stim.get(key)
    return cast("Mapping[str, dict[str, Any]]", raw) if isinstance(raw, Mapping) else {}


def _str_mapping(stim: Mapping[str, Any], key: str) -> Mapping[str, str]:
    raw = stim.get(key)
    return cast("Mapping[str, str]", raw) if isinstance(raw, Mapping) else {}


def blind_built_round_to_api(
    b: BuiltTemplateRound,
    *,
    tries: int | None = None,
    strip_stimulus_keys: Collection[str] = ("round",),
) -> BlindTemplateRoundOut:
    """Convert a `BuiltTemplateRound` into its blinded learner-facing HTTP response (`BlindTemplateRoundOut`)."""
    built = b.built
    step = b.spec.steps[b.level] if b.level is not None and 0 <= b.level < len(b.spec.steps) else b.spec.steps[0]
    stim = _strip_stimulus(built.stimulus, strip_stimulus_keys)
    opt_captions = _str_mapping(stim, "option_captions")
    opt_clocks = _dict_mapping(stim, "option_clocks")
    opt_fractions = _dict_mapping(stim, "option_fractions")
    opt_drawings = _dict_mapping(stim, "option_drawings")
    piece_captions = _str_mapping(stim, "piece_captions")
    piece_drawings = _dict_mapping(stim, "piece_drawings")
    return BlindTemplateRoundOut(
        template_id=b.template_id,
        template_version=b.template_version,
        content_hash=b.content_hash,
        snapshots=dict(b.snapshots),
        seed=b.seed,
        level=b.level,
        choices=b.choices,
        scoring=b.spec.mechanics.scoring,
        interaction=b.spec.mechanics.interaction,
        option_renderer=b.spec.mechanics.option_renderer,
        skills=list(b.spec.curriculum.skills),
        prompt=built.prompt,
        say=built.say,
        lead=list(built.lead),
        hear=built.hear,
        pictures=list(built.pictures),
        options=[
            BlindTemplateOptionOut(
                id=o.id,
                label=o.label,
                word=o.word,
                picture=o.picture,
                caption=opt_captions.get(o.id, ""),
                clock=opt_clocks.get(o.id),
                fraction=opt_fractions.get(o.id),
                drawing=opt_drawings.get(o.id),
            )
            for o in built.options
        ],
        pieces=[
            TemplatePieceOut(
                id=pc.id,
                label=pc.label,
                word=pc.word,
                picture=pc.picture,
                caption=piece_captions.get(pc.id, ""),
                drawing=piece_drawings.get(pc.id),
            )
            for pc in built.pieces
        ],
        places=[
            BlindTemplatePlaceOut(
                id=pl.id,
                label=pl.label,
                word=pl.word,
                picture=pl.picture,
            )
            for pl in built.places
        ],
        stimulus=stim,
        read_aloud=step.aids.read_aloud,
        say_on_hover=step.aids.say_on_hover,
        tries=tries,
    )


def built_round_to_api(
    b: BuiltTemplateRound,
    *,
    tries: int | None = None,
    strip_stimulus_keys: Collection[str] = ("round",),
) -> TemplateRoundOut:
    """Convert a `BuiltTemplateRound` into its full unblinded response (`TemplateRoundOut`, with keys/feedback).

    Intended for trusted review/authoring previews or offline-feedback bundles; learner-facing routes should use
    `blind_built_round_to_api`."""
    built = b.built
    step = b.spec.steps[b.level] if b.level is not None and 0 <= b.level < len(b.spec.steps) else b.spec.steps[0]
    stim = _strip_stimulus(built.stimulus, strip_stimulus_keys)
    opt_captions = _str_mapping(stim, "option_captions")
    opt_clocks = _dict_mapping(stim, "option_clocks")
    opt_fractions = _dict_mapping(stim, "option_fractions")
    opt_drawings = _dict_mapping(stim, "option_drawings")
    piece_captions = _str_mapping(stim, "piece_captions")
    piece_drawings = _dict_mapping(stim, "piece_drawings")
    return TemplateRoundOut(
        template_id=b.template_id,
        template_version=b.template_version,
        content_hash=b.content_hash,
        snapshots=dict(b.snapshots),
        seed=b.seed,
        level=b.level,
        choices=b.choices,
        scoring=b.spec.mechanics.scoring,
        interaction=b.spec.mechanics.interaction,
        option_renderer=b.spec.mechanics.option_renderer,
        skills=list(b.spec.curriculum.skills),
        prompt=built.prompt,
        say=built.say,
        lead=list(built.lead),
        hear=built.hear,
        pictures=list(built.pictures),
        options=[
            TemplateOptionOut(
                id=o.id,
                label=o.label,
                word=o.word,
                picture=o.picture,
                correct=o.correct,
                feedback=o.feedback,
                distractor=o.distractor,
                reveal=o.reveal,
                caption=opt_captions.get(o.id, ""),
                clock=opt_clocks.get(o.id),
                fraction=opt_fractions.get(o.id),
                drawing=opt_drawings.get(o.id),
            )
            for o in built.options
        ],
        answer=built.answer,
        pieces=[
            TemplatePieceOut(
                id=pc.id,
                label=pc.label,
                word=pc.word,
                picture=pc.picture,
                caption=piece_captions.get(pc.id, ""),
                drawing=piece_drawings.get(pc.id),
            )
            for pc in built.pieces
        ],
        places=[
            TemplatePlaceOut(
                id=pl.id,
                label=pl.label,
                word=pl.word,
                picture=pl.picture,
                takes=list(pl.takes),
                holds=pl.holds if pl.holds is not None else len(pl.takes),
            )
            for pl in built.places
        ],
        done_feedback=built.done_feedback,
        stimulus=stim,
        read_aloud=step.aids.read_aloud,
        say_on_hover=step.aids.say_on_hover,
        tries=tries,
    )
