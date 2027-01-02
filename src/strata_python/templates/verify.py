"""Six-layer programmatic verifier for `RoundTemplate` specifications.

Runs fastest-first (`schema` -> `generator` -> `references` -> `sweep` -> `distribution` -> `assets`) and returns a
machine-readable `VerificationReport` with stable issue codes and JSON Pointer paths so `strata-agent` can patch drafts
in one turn before spending time on screenshots or blind `round-review`."""

from __future__ import annotations

import json
import random
import re
import string
import time
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from strata_python.templates.model import (
    FORBIDDEN_PHRASES,
    RAW_ICON_PREFIXES,
    BuiltRound,
    Generator,
    GeneratorRegistry,
    IssueSeverity,
    IssueStage,
    RoundTemplate,
    SampleResponses,
    Step,
    StepStats,
    VerificationContext,
    VerificationIssue,
    VerificationReport,
    VerifyMode,
    WordEntry,
    all_snapshot_pins,
    canonical_model_hash,
)
from strata_python.templates.overlay import (
    TemplateOverlay,
    bind_overlay,
    check_overlay_eligibility,
    extract_overlay_binding,
    overlay_input_kinds,
)
from strata_python.templates.pool import pool_entries

DRAFT_SEEDS = 200
PUBLISH_SEEDS = 1000
POOL_ENTRY_SEEDS = 3
_RAW_ICON_PREFIXES = RAW_ICON_PREFIXES
_FORBIDDEN_PHRASES = FORBIDDEN_PHRASES
_UNEXPANDED_BRACE_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}")
_FORMATTER = string.Formatter()
_SECRET_KEYS = ("answer", "key", "done_feedback", "trap")
_OPTION_SECRET_KEYS = ("correct", "feedback", "distractor", "reveal")
_PLACE_SECRET_KEYS = ("takes", "holds")


def content_hash(template: RoundTemplate) -> str:
    """SHA-256 hex digest of the canonical JSON representation of a validated `RoundTemplate`."""
    return canonical_model_hash(template)


def _round_signature(built: BuiltRound) -> str:
    return json.dumps(asdict(built), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def strip_answer(built: BuiltRound) -> dict[str, Any]:
    """Return the blind learner-facing view of a built round with answer keys and feedback stripped."""
    d: dict[str, Any] = asdict(built)
    for key in _SECRET_KEYS:
        d.pop(key, None)
    d["options"] = [{k: v for k, v in opt.items() if k not in _OPTION_SECRET_KEYS} for opt in d.get("options", ())]
    d["places"] = [{k: v for k, v in plc.items() if k not in _PLACE_SECRET_KEYS} for plc in d.get("places", ())]
    stim = d.get("stimulus")
    if isinstance(stim, dict) and "mixes" in stim:
        stim_d = cast("dict[str, Any]", stim)
        d["stimulus"] = {k: v for k, v in stim_d.items() if k != "mixes"}
    return d


def _pointer(loc: Iterable[object]) -> str:
    parts = [str(x) for x in loc]
    return "/" + "/".join(parts) if parts else "/"


def _issue(
    issues: list[VerificationIssue],
    code: str,
    stage: IssueStage,
    path: str,
    message: str,
    *,
    severity: IssueSeverity = "error",
    step: int | None = None,
    seed: int | None = None,
    hint: str = "",
) -> None:
    issues.append(
        VerificationIssue(
            code=code,
            severity=severity,
            stage=stage,
            path=path,
            step=step,
            seed=seed,
            message=message,
            hint=hint,
        )
    )


def _iter_wording_texts(template: RoundTemplate) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    w = template.wording
    for field_name in ("prompt", "say", "hear", "success", "wrong", "reveal"):
        val = getattr(w, field_name)
        if isinstance(val, str):
            out.append((f"/wording/{field_name}", val))
        else:
            for variant, text in val.items():
                out.append((f"/wording/{field_name}/{variant}", text))
    if isinstance(w.lead, dict):
        for variant, lines in w.lead.items():
            for idx, line in enumerate(lines):
                out.append((f"/wording/lead/{variant}/{idx}", line))
    else:
        for idx, line in enumerate(w.lead):
            out.append((f"/wording/lead/{idx}", line))
    return out


def _check_wording(
    template: RoundTemplate,
    allowed: frozenset[str],
    issues: list[VerificationIssue],
) -> None:
    allowed_hint = ", ".join(f"{{{p}}}" for p in sorted(allowed)) or "none"
    for path, text in _iter_wording_texts(template):
        if not text:
            continue
        for pat in _FORBIDDEN_PHRASES:
            if pat.search(text):
                _issue(
                    issues,
                    "WORDING_FORBIDDEN_PHRASE",
                    "generator",
                    path,
                    f"Wording contains disallowed age or personal phrasing matching {pat.pattern!r}.",
                    hint="Refer to 'a learner' without ages, birth dates or personal details.",
                )
                break
        try:
            parsed = list(_FORMATTER.parse(text))
        except ValueError as e:
            _issue(
                issues,
                "WORDING_SYNTAX",
                "generator",
                path,
                f"Malformed format string: {e}",
                hint="Escape literal braces as '{{' and '}}'.",
            )
            continue
        for _, field_name, _, _ in parsed:
            if field_name is None:
                continue
            root = field_name.split(".", 1)[0].split("[", 1)[0]
            if root not in allowed:
                _issue(
                    issues,
                    "WORDING_UNKNOWN_PLACEHOLDER",
                    "generator",
                    path,
                    f"Placeholder '{{{root}}}' is not declared by generator '{template.generator.ref}'.",
                    hint=f"Use one of: {allowed_hint}.",
                )


def _check_picture_ref(
    name: str,
    path: str,
    ctx: VerificationContext,
    issues: list[VerificationIssue],
    *,
    require_regions: bool = False,
    step: int | None = None,
    seed: int | None = None,
    stage: IssueStage = "references",
) -> None:
    lower = name.strip().lower()
    if lower.startswith(_RAW_ICON_PREFIXES):
        _issue(
            issues,
            "REF_UNKNOWN_PICTURE",
            stage,
            path,
            f"Raw icon-set ID {name!r} is not allowed; use a descriptive strata-etch name.",
            step=step,
            seed=seed,
            hint="Replace with the concept heading or prefixed `map:`/`diagram:` name.",
        )
        return
    if ctx.etch_assets is None:
        return
    asset = ctx.etch_assets.get(name) or ctx.etch_assets.get(lower)
    if asset is None:
        _issue(
            issues,
            "REF_UNKNOWN_PICTURE",
            stage,
            path,
            f"Picture {name!r} is missing or unapproved in the pinned etch_manifest.",
            step=step,
            seed=seed,
            hint="Use an approved descriptive name from etch_manifest or request the picture in strata-etch.",
        )
        return
    if require_regions and not asset.regions:
        _issue(
            issues,
            "REF_MISSING_REGIONS",
            stage,
            path,
            f"Picture {name!r} is used with `hotspot_tap` but defines no regions.",
            step=step,
            seed=seed,
            hint="Add normalised `0..1` regions to the picture in strata-etch.",
        )


def _check_references(
    template: RoundTemplate,
    gen: Generator,
    base_params: BaseModel,
    data_model: BaseModel,
    ctx: VerificationContext,
    issues: list[VerificationIssue],
    overlays: Collection[TemplateOverlay] | None = None,
) -> None:
    cur = template.curriculum
    own_skills = {link.skill for link in cur.skills}
    for idx, link in enumerate(cur.skills):
        if link.skill not in ctx.curriculum_skills:
            _issue(
                issues,
                "REF_UNKNOWN_SKILL",
                "references",
                f"/curriculum/skills/{idx}/skill",
                f"Skill {link.skill!r} is not in the pinned curriculum_bundle.",
            )
    for idx, misc in enumerate(cur.misconceptions):
        if misc not in ctx.curriculum_misconceptions:
            _issue(
                issues,
                "REF_UNKNOWN_SKILL",
                "references",
                f"/curriculum/misconceptions/{idx}",
                f"Misconception {misc!r} is not in the pinned curriculum_bundle.",
            )
    if (
        template.role == "transfer"
        and not cur.transfer_for
        and not _has_resolvable_dynamic_transfer(template, overlays)
    ):
        _issue(
            issues,
            "REF_TRANSFER_MISMATCH",
            "references",
            "/curriculum/transfer_for",
            "Templates with role 'transfer' must list at least one skill in `transfer_for`.",
        )
    elif template.role != "transfer" and cur.transfer_for:
        _issue(
            issues,
            "REF_TRANSFER_MISMATCH",
            "references",
            "/curriculum/transfer_for",
            f"Templates with role {template.role!r} must not populate `transfer_for`.",
        )
    for idx, tid in enumerate(cur.transfer_for):
        if tid not in ctx.curriculum_skills:
            _issue(
                issues,
                "REF_UNKNOWN_SKILL",
                "references",
                f"/curriculum/transfer_for/{idx}",
                f"Transfer skill {tid!r} is not in the pinned curriculum_bundle.",
            )
    for idx, wid in enumerate(template.scheduling.wait_on_skills):
        if wid in own_skills:
            _issue(
                issues,
                "REF_WAIT_CYCLE",
                "references",
                f"/scheduling/wait_on_skills/{idx}",
                f"`wait_on_skills` references the template's own skill {wid!r}.",
            )
        elif wid not in ctx.curriculum_skills:
            _issue(
                issues,
                "REF_UNKNOWN_SKILL",
                "references",
                f"/scheduling/wait_on_skills/{idx}",
                f"`wait_on_skills` skill {wid!r} is not in the pinned curriculum_bundle.",
            )
    for s_idx, step in enumerate(template.steps):
        for t_idx, trap in enumerate(step.traps):
            if trap not in ctx.curriculum_misconceptions:
                _issue(
                    issues,
                    "REF_UNKNOWN_SKILL",
                    "references",
                    f"/steps/{s_idx}/traps/{t_idx}",
                    f"Trap {trap!r} is not in the pinned curriculum_bundle misconceptions.",
                    step=s_idx,
                )
    for idx, binding in enumerate(cur.scales):
        allowed_params = ctx.curriculum_scales.get(binding.scale)
        if allowed_params is None:
            _issue(
                issues,
                "REF_UNKNOWN_SCALE",
                "references",
                f"/curriculum/scales/{idx}/scale",
                f"Scale {binding.scale!r} is not in the pinned curriculum_bundle.",
            )
        elif binding.param not in allowed_params:
            _issue(
                issues,
                "REF_UNKNOWN_SCALE",
                "references",
                f"/curriculum/scales/{idx}/param",
                f"Parameter {binding.param!r} is not valid for scale {binding.scale!r}.",
                hint=f"Expected one of: {', '.join(sorted(allowed_params))}.",
            )
    is_hotspot = template.mechanics.interaction == "hotspot_tap"
    for name, inp in template.inputs.items():
        if inp.source not in ctx.input_sources:
            _issue(
                issues,
                "REF_UNKNOWN_INPUT",
                "references",
                f"/inputs/{name}/source",
                f"Input source {inp.source!r} is not present in pinned input_sources.",
            )
        if inp.picture is not None:
            _check_picture_ref(
                inp.picture,
                f"/inputs/{name}/picture",
                ctx,
                issues,
                require_regions=is_hotspot,
            )
    _check_picture_ref(template.icon.picture, "/icon/picture", ctx, issues)
    pic_refs_fn = getattr(gen, "picture_refs", None)
    if callable(pic_refs_fn):
        entries = pool_entries(base_params) or (base_params,)
        refs = dict.fromkeys(ref for p in entries for ref in cast("Iterable[str]", pic_refs_fn(p, data_model)))
        for p_idx, ref_name in enumerate(refs):
            _check_picture_ref(
                ref_name,
                f"/generator/data/{p_idx}",
                ctx,
                issues,
                require_regions=is_hotspot,
            )
    _check_overlay_references(template, overlays, issues)


def _has_resolvable_dynamic_transfer(
    template: RoundTemplate,
    overlays: Collection[TemplateOverlay] | None,
) -> bool:
    if not template.curriculum.dynamic_skills:
        return False
    try:
        binding = extract_overlay_binding(template)
    except ValidationError:
        return False
    if binding is None:
        return False
    input_kinds = overlay_input_kinds(template)
    if len(input_kinds) > 1 or (len(input_kinds) == 1 and input_kinds[0] != binding.overlay_kind):
        return False
    if overlays is None:
        return True
    return any(
        check_overlay_eligibility(template, ov, binding=binding).eligible
        and bool(bind_overlay(template, ov, binding=binding).transfer_for)
        for ov in overlays
    )


def _check_overlay_references(
    template: RoundTemplate,
    overlays: Collection[TemplateOverlay] | None,
    issues: list[VerificationIssue],
) -> None:
    try:
        binding = extract_overlay_binding(template)
    except ValidationError as exc:
        for err in exc.errors():
            _issue(
                issues,
                "REF_OVERLAY_KIND_MISMATCH",
                "references",
                f"/extensions/overlay{_pointer(err['loc']).rstrip('/')}",
                err["msg"],
            )
        return
    input_kinds = overlay_input_kinds(template)
    if len(input_kinds) > 1:
        _issue(
            issues,
            "REF_OVERLAY_KIND_MISMATCH",
            "references",
            "/inputs",
            f"Template declares conflicting overlay input kinds: {', '.join(input_kinds)}.",
        )
        return
    input_kind = input_kinds[0] if input_kinds else None
    if binding is None and input_kind is None:
        return
    if binding is not None and input_kind is not None and binding.overlay_kind != input_kind:
        _issue(
            issues,
            "REF_OVERLAY_KIND_MISMATCH",
            "references",
            "/extensions/overlay/overlay_kind",
            f"Overlay binding kind {binding.overlay_kind!r} disagrees with input source kind {input_kind!r}.",
        )
        return
    if overlays is None:
        return
    expected_kind = binding.overlay_kind if binding is not None else input_kind
    same_kind = [ov for ov in overlays if ov.overlay_kind == expected_kind]
    if not same_kind:
        _issue(
            issues,
            "REF_OVERLAY_KIND_MISMATCH",
            "references",
            "/extensions/overlay" if binding is not None else "/inputs",
            f"No overlay of kind {expected_kind!r} is available in the provided overlay pool.",
        )
        return
    if not any(check_overlay_eligibility(template, ov, binding=binding).eligible for ov in same_kind):
        req = ", ".join(binding.required_affordances) if binding is not None else ""
        _issue(
            issues,
            "REF_OVERLAY_AFFORDANCE_UNMET",
            "references",
            "/extensions/overlay/required_affordances",
            f"No {expected_kind!r} overlay satisfies required affordances: {req}.",
        )


def _wordlist_lookup(ctx: VerificationContext, template: RoundTemplate) -> dict[str, WordEntry]:
    if not ctx.wordlists:
        return {}
    merged: dict[str, WordEntry] = {}
    for inp in template.inputs.values():
        wl = ctx.wordlists.get(inp.source)
        if wl:
            for entry in wl.values():
                merged[entry.word.strip().lower()] = entry
                merged[entry.id.strip().lower()] = entry
    return merged


def _check_tokens(
    text: str,
    path: str,
    step_idx: int,
    seed: int,
    issues: list[VerificationIssue],
) -> None:
    if _UNEXPANDED_BRACE_RE.search(text) or any(pref in text.lower() for pref in _RAW_ICON_PREFIXES):
        _issue(
            issues,
            "SWEEP_UNEXPANDED_TOKEN",
            "sweep",
            path,
            f"Built text contains an unexpanded placeholder or raw icon-set ID: {text!r}.",
            step=step_idx,
            seed=seed,
        )


def _check_scoring(
    template: RoundTemplate,
    gen: Generator,
    built: BuiltRound,
    step_idx: int,
    seed: int,
    issues: list[VerificationIssue],
) -> str | None:
    scoring = template.mechanics.scoring
    if scoring == "option_match":
        opts = built.options
        ids = [o.id for o in opts]
        right = [o for o in opts if o.correct]
        labels = [o.label for o in opts if o.label]
        step = template.steps[step_idx]
        if len(opts) < 2:
            _issue(issues, "SWEEP_OPTION_SHAPE", "sweep", "/options", "Fewer than 2 options.", step=step_idx, seed=seed)
        if step.choices is not None and len(opts) != step.choices:
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                f"/steps/{step_idx}/choices",
                f"Built {len(opts)} options, expected {step.choices}.",
                step=step_idx,
                seed=seed,
            )
        if len(set(ids)) != len(ids):
            _issue(issues, "SWEEP_OPTION_SHAPE", "sweep", "/options", "Duplicate option IDs.", step=step_idx, seed=seed)
        if len(right) != 1:
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/options",
                f"Expected exactly 1 correct option, got {len(right)}.",
                step=step_idx,
                seed=seed,
            )
            return None
        if built.answer != right[0].id:
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/answer",
                f"Round answer {built.answer!r} does not match correct option ID {right[0].id!r}.",
                step=step_idx,
                seed=seed,
            )
        if len(set(labels)) != len(labels):
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/options",
                "Duplicate printed option labels.",
                step=step_idx,
                seed=seed,
            )
        if any(not o.feedback.strip() for o in opts):
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/options",
                "One or more options have empty feedback.",
                step=step_idx,
                seed=seed,
            )
        v_right = gen.check(built.key, {"option_id": right[0].id})
        if not v_right.correct:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                f"check() rejected the right option {right[0].id!r}.",
                step=step_idx,
                seed=seed,
            )
        for wrong_opt in opts:
            if wrong_opt.correct:
                continue
            v_wrong = gen.check(built.key, {"option_id": wrong_opt.id})
            if v_wrong.correct:
                _issue(
                    issues,
                    "SWEEP_CHECK_FAILED",
                    "sweep",
                    "/generator",
                    f"check() accepted wrong option {wrong_opt.id!r}.",
                    step=step_idx,
                    seed=seed,
                )
        return right[0].word or right[0].label or right[0].id

    if scoring == "arrangement_match":
        piece_ids = [p.id for p in built.pieces]
        place_ids = [p.id for p in built.places]
        if not piece_ids or not place_ids:
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/pieces",
                "Arrangement round needs at least one piece and one place.",
                step=step_idx,
                seed=seed,
            )
        if len(set(piece_ids)) != len(piece_ids) or len(set(place_ids)) != len(place_ids):
            _issue(
                issues,
                "SWEEP_OPTION_SHAPE",
                "sweep",
                "/pieces",
                "Duplicate piece or place IDs.",
                step=step_idx,
                seed=seed,
            )
        _check_sample_responses(gen, built, step_idx, seed, issues, require_hook=False)
        return built.answer or json.dumps(built.key, sort_keys=True)

    if scoring == "verifier_check":
        _check_sample_responses(gen, built, step_idx, seed, issues, require_hook=True)
        verify_fn = getattr(gen, "verify_round", None)
        if callable(verify_fn):
            for problem in cast("Iterable[str]", verify_fn(built, built.key)):
                _issue(
                    issues,
                    "SWEEP_ROUND_INVALID",
                    "sweep",
                    "/generator",
                    str(problem),
                    step=step_idx,
                    seed=seed,
                )
        return built.answer or json.dumps(built.key, sort_keys=True)

    if not built.key and not built.target_word:
        _issue(
            issues,
            "SWEEP_ROUND_INVALID",
            "sweep",
            "/generator",
            f"Scoring mode {scoring!r} needs a non-empty `key` or `target_word` reference.",
            step=step_idx,
            seed=seed,
        )
    return built.target_word or json.dumps(built.key, sort_keys=True)


_NEUTRAL_REASONS = frozenset({"answered", "unscored", "review"})


def _check_sample_responses(
    gen: Generator,
    built: BuiltRound,
    step_idx: int,
    seed: int,
    issues: list[VerificationIssue],
    *,
    require_hook: bool,
) -> None:
    sample_fn = getattr(gen, "sample_responses", None)
    if not callable(sample_fn):
        if require_hook:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                "Generator for `verifier_check` must implement `sample_responses(built, key)`.",
                step=step_idx,
                seed=seed,
            )
        return
    samples = cast("SampleResponses", sample_fn(built, built.key))
    if not samples.valid and not samples.neutral:
        _issue(
            issues,
            "SWEEP_CHECK_FAILED",
            "sweep",
            "/generator",
            "`sample_responses()` returned no valid responses to verify.",
            step=step_idx,
            seed=seed,
        )
    for resp in samples.valid:
        verdict = gen.check(built.key, resp)
        if not verdict.correct or verdict.score != 1.0:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                f"check() rejected valid response {resp!r} (got correct={verdict.correct}, score={verdict.score}).",
                step=step_idx,
                seed=seed,
            )
    for resp in samples.neutral:
        verdict = gen.check(built.key, resp)
        if verdict.correct or verdict.score != 0.0 or verdict.reason not in _NEUTRAL_REASONS:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                f"check() marked neutral response {resp!r} (got correct={verdict.correct}, reason={verdict.reason!r}).",
                step=step_idx,
                seed=seed,
            )
    for resp in samples.invalid:
        verdict = gen.check(built.key, resp)
        if verdict.correct:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                f"check() accepted invalid response {resp!r}.",
                step=step_idx,
                seed=seed,
            )
    for trap in samples.traps:
        verdict = gen.check(built.key, trap.response)
        if verdict.correct or verdict.reason != trap.misconception:
            _issue(
                issues,
                "SWEEP_CHECK_FAILED",
                "sweep",
                "/generator",
                f"Trap response {trap.response!r} expected wrong with reason {trap.misconception!r}, got correct={verdict.correct} reason={verdict.reason!r}.",
                step=step_idx,
                seed=seed,
            )


def _step_signature(step: Step) -> tuple[object, ...]:
    return (
        step.choices,
        step.scaffolding,
        step.aids.model_dump(mode="json"),
        json.dumps(step.params, sort_keys=True),
        step.traps,
    )


def _sweep_step(
    template: RoundTemplate,
    gen: Generator,
    params_model: BaseModel,
    data_model: BaseModel,
    ctx: VerificationContext,
    step_idx: int,
    step: Step,
    seeds: int,
    mode: VerifyMode,
    words: dict[str, WordEntry],
    issues: list[VerificationIssue],
) -> StepStats:
    answers: Counter[str] = Counter()
    slots: Counter[int] = Counter()
    option_slots = 0
    trap_hits: Counter[str] = Counter()
    seen_issues: set[tuple[str, str]] = set()
    missing_clips: set[str] = set()
    merged_params = {**template.generator.params, **step.params}
    names_mode = str(merged_params.get("names_mode", ""))
    expected_fn = getattr(gen, "expected_cardinality", None)
    entries = pool_entries(params_model)
    expected_card: int | None = (
        cast("int | None", expected_fn(params_model, data_model, step)) if callable(expected_fn) else None
    )
    if entries:
        expected_card = len(entries)
    # "Which one is on the right?" is answered by where a tile is, so its right tile cannot be spread over the slots.
    placed_fn = getattr(gen, "answer_is_a_place", None)
    # A pool has to be all such questions: one of them would excuse unshuffled tiles in the rest.
    placed = callable(placed_fn) and all(placed_fn(e) for e in entries or [params_model])

    def once(code: str, stage: IssueStage, path: str, msg: str, seed: int, severity: IssueSeverity = "error") -> None:
        key = (code, path)
        if key not in seen_issues:
            seen_issues.add(key)
            _issue(issues, code, stage, path, msg, severity=severity, step=step_idx, seed=seed)

    for seed in range(seeds):
        try:
            built = gen.generate(ctx, params_model, data_model, template.wording, step, random.Random(seed))  # noqa: S311
        except Exception as exc:
            once("SWEEP_CRASH", "sweep", f"/steps/{step_idx}", f"Generator raised {type(exc).__name__}: {exc}", seed)
            continue

        if seed < 5 or seed % 25 == 0:
            try:
                built_sig = _round_signature(built)
            except Exception as exc:
                once(
                    "SWEEP_CRASH",
                    "sweep",
                    f"/steps/{step_idx}",
                    f"Round is not JSON-serialisable ({type(exc).__name__}: {exc})",
                    seed,
                )
                continue
            try:
                rebuilt = gen.generate(ctx, params_model, data_model, template.wording, step, random.Random(seed))  # noqa: S311
                same = built_sig == _round_signature(rebuilt)
            except Exception as exc:
                once(
                    "SWEEP_CRASH",
                    "sweep",
                    f"/steps/{step_idx}",
                    f"Rebuild raised {type(exc).__name__}: {exc}",
                    seed,
                )
                continue
            if not same:
                once("SWEEP_NONDETERMINISTIC", "sweep", f"/steps/{step_idx}", "Same seed produced two rounds.", seed)

        if not built.prompt.strip():
            once("SWEEP_BLANK_TEXT", "sweep", f"/steps/{step_idx}/prompt", "Prompt is empty.", seed)
        if mode == "publish" and built.stimulus.get("needs_today"):
            # The templates check rebuilds a round from its seed and has nowhere to take the device's date from.
            once(
                "SWEEP_NEEDS_TODAY",
                "sweep",
                f"/steps/{step_idx}",
                "A round that waits for the device's date cannot be marked from a template.",
                seed,
            )
        _check_tokens_once(built.prompt, "/wording/prompt", step_idx, seed, seen_issues, issues)
        if built.say:
            _check_tokens_once(built.say, "/wording/say", step_idx, seed, seen_issues, issues)
        for line in built.lead:
            _check_tokens_once(line, "/wording/lead", step_idx, seed, seen_issues, issues)

        blind = strip_answer(built)
        if any(k in blind for k in _SECRET_KEYS):
            once("SWEEP_ANSWER_LEAK", "sweep", "/options", "Blind view still exposes a secret key field.", seed)
        if step.aids.hide_cue and built.target_word:
            pat = re.compile(rf"\b{re.escape(built.target_word)}\b", re.IGNORECASE)
            if pat.search(built.prompt):
                once(
                    "SWEEP_ANSWER_LEAK",
                    "sweep",
                    "/wording/prompt",
                    f"`hide_cue` is enabled but prompt reveals target word {built.target_word!r}.",
                    seed,
                )

        if ctx.etch_assets is not None:
            for pic in built.pictures:
                _check_picture_ref_once(pic, "/pictures", ctx, step_idx, seed, seen_issues, issues)
            for opt in built.options:
                if opt.picture:
                    _check_picture_ref_once(opt.picture, "/options", ctx, step_idx, seed, seen_issues, issues)
            for piece in built.pieces:
                if piece.picture:
                    _check_picture_ref_once(piece.picture, "/pieces", ctx, step_idx, seed, seen_issues, issues)
            for plc in built.places:
                if plc.picture:
                    _check_picture_ref_once(plc.picture, "/places", ctx, step_idx, seed, seen_issues, issues)

        if names_mode == "told" and built.target_word and words:
            target = words.get(built.target_word.strip().lower())
            forbidden_words = {built.target_word.strip().lower()}
            if target is not None:
                forbidden_words.update(a.strip().lower() for a in target.aliases)
                forbidden_words.update(c.strip().lower() for c in target.related_confusables)
            for opt in built.options:
                if opt.correct:
                    continue
                opt_word = opt.word.strip().lower()
                opt_entry = words.get(opt_word)
                if opt_word in forbidden_words or (
                    opt_entry is not None and opt_entry.id.strip().lower() in forbidden_words
                ):
                    once(
                        "SWEEP_CONFUSABLE_OPTION",
                        "sweep",
                        "/options",
                        f"Wrong option {opt.word!r} matches or is confusable with target {built.target_word!r}.",
                        seed,
                    )

        step_issues_before = len(issues)
        try:
            ans = _check_scoring(template, gen, built, step_idx, seed, issues)
        except Exception as exc:
            once(
                "SWEEP_CRASH",
                "sweep",
                f"/steps/{step_idx}",
                f"Scoring raised {type(exc).__name__}: {exc}",
                seed,
            )
            continue
        # Keep duplicate sweep findings quiet on subsequent seeds.
        if len(issues) > step_issues_before:
            kept: list[VerificationIssue] = issues[:step_issues_before]
            for new_iss in issues[step_issues_before:]:
                key = (new_iss.code, new_iss.path)
                if key not in seen_issues:
                    seen_issues.add(key)
                    kept.append(new_iss)
            issues[:] = kept

        if ans is not None:
            # A pool varies the question; two different questions may share an answer.
            answers[json.dumps(built.key, sort_keys=True) if entries else ans] += 1
        if template.mechanics.scoring == "option_match":
            option_slots = max(option_slots, len(built.options))
            for idx, opt in enumerate(built.options):
                if opt.correct:
                    slots[idx] += 1
                    break
        if built.trap:
            trap_hits[built.trap] += 1
        for opt in built.options:
            if opt.distractor:
                trap_hits[opt.distractor] += 1

        if mode == "publish" and template.scheduling.requires_audio_clips and ctx.available_clips is not None:
            for spoken in (built.say or built.prompt, *built.lead):
                clean = spoken.strip()
                if clean and clean not in ctx.available_clips:
                    missing_clips.add(clean)

    for line in sorted(missing_clips):
        _issue(
            issues,
            "ASSETS_CLIP_MISSING",
            "assets",
            f"/steps/{step_idx}",
            f"Required voice clip missing for line: {line!r}.",
            step=step_idx,
        )

    variety_floor = min(3, expected_card) if expected_card is not None else 3
    if seeds >= 50 and variety_floor > 1 and len(answers) < variety_floor:
        _issue(
            issues,
            "DIST_LOW_VARIETY",
            "distribution",
            f"/steps/{step_idx}",
            f"Only {len(answers)} distinct answer(s) across {seeds} seeds (expected at least {variety_floor}).",
            step=step_idx,
        )

    slot_max_share: float | None = None
    if template.mechanics.scoring == "option_match" and slots:
        k = max(option_slots, len(slots))
        slot_max_share = round(max(slots.values()) / seeds, 3)
        if not placed and seeds >= 100 and k >= 2 and slot_max_share > (1.0 / k) + 0.15:
            _issue(
                issues,
                "DIST_SLOT_BIAS",
                "distribution",
                f"/steps/{step_idx}",
                f"Correct answer slot share {slot_max_share:.3f} exceeds balanced bound for {k} slots.",
                step=step_idx,
                hint="Shuffle options with the seeded RNG before returning BuiltRound, or, where the question is which place a "
                "tile is in, say so in the generator's `answer_is_a_place(params)`.",
            )

    if seeds >= 50:
        for trap_id in step.traps:
            if trap_hits[trap_id] == 0:
                _issue(
                    issues,
                    "DIST_TRAP_NEVER_FIRES",
                    "distribution",
                    f"/steps/{step_idx}/traps",
                    f"Declared trap {trap_id!r} never fired across {seeds} seeds.",
                    severity="error" if mode == "publish" else "warning",
                    step=step_idx,
                )

    most_common = round(max(answers.values()) / seeds, 3) if answers else 0.0
    return StepStats(
        step=step_idx,
        seeds_run=seeds,
        distinct_answers=len(answers),
        expected_cardinality=expected_card,
        most_common_share=most_common,
        slot_max_share=slot_max_share,
        trap_hits=dict(sorted(trap_hits.items())),
    )


def _check_tokens_once(
    text: str,
    path: str,
    step_idx: int,
    seed: int,
    seen: set[tuple[str, str]],
    issues: list[VerificationIssue],
) -> None:
    if ("SWEEP_UNEXPANDED_TOKEN", path) in seen:
        return
    before = len(issues)
    _check_tokens(text, path, step_idx, seed, issues)
    if len(issues) > before:
        seen.add(("SWEEP_UNEXPANDED_TOKEN", path))


def _check_picture_ref_once(
    pic: str,
    path: str,
    ctx: VerificationContext,
    step_idx: int,
    seed: int,
    seen: set[tuple[str, str]],
    issues: list[VerificationIssue],
) -> None:
    before = len(issues)
    _check_picture_ref(pic, path, ctx, issues, step=step_idx, seed=seed, stage="sweep")
    if len(issues) > before:
        iss = issues[-1]
        key = (iss.code, iss.path)
        if key in seen:
            issues.pop()
        else:
            seen.add(key)


def _sweep_pool(
    template: RoundTemplate,
    gen: Generator,
    params_model: BaseModel,
    data_model: BaseModel,
    ctx: VerificationContext,
    step_idx: int,
    step: Step,
    seeds: int,
    mode: VerifyMode,
    words: dict[str, WordEntry],
    issues: list[VerificationIssue],
) -> None:
    """Prove every entry of a pool on its own: a seeded sweep of the whole pool may never draw one of them."""
    seen = {(i.code, i.step, i.message) for i in issues}
    for index, entry in enumerate(pool_entries(params_model)):
        found: list[VerificationIssue] = []
        # Fewer seeds than the distribution checks need, so only the soundness checks run.
        _sweep_step(
            template, gen, entry, data_model, ctx, step_idx, step, min(seeds, POOL_ENTRY_SEEDS), mode, words, found
        )
        for issue in found:
            if (issue.code, issue.step, issue.message) not in seen:
                seen.add((issue.code, issue.step, issue.message))
                issues.append(issue.model_copy(update={"path": f"/steps/{step_idx}/params/one_of/{index}"}))


def verify_template(
    raw: RoundTemplate | Mapping[str, Any],
    registry: GeneratorRegistry,
    ctx: VerificationContext,
    *,
    mode: VerifyMode = "draft",
    seeds: int | None = None,
    overlays: Collection[TemplateOverlay] | None = None,
) -> VerificationReport:
    """Verify a candidate `RoundTemplate` across all six layers and return a structured `VerificationReport`."""
    started = time.monotonic()
    issues: list[VerificationIssue] = []
    snaps = dict(ctx.snapshots)
    snapshot_pins = all_snapshot_pins(ctx)

    # Layer 1: strict envelope schema.
    if isinstance(raw, RoundTemplate):
        template = raw
    else:
        try:
            template = RoundTemplate.model_validate(raw)
        except ValidationError as exc:
            for err in exc.errors():
                _issue(issues, "SCHEMA_INVALID", "schema", _pointer(err["loc"]), err["msg"])
            return VerificationReport(
                ok=False,
                mode=mode,
                snapshots=snaps,
                snapshot_pins=snapshot_pins,
                duration_ms=int((time.monotonic() - started) * 1000),
                issues=issues,
            )

    digest = content_hash(template)

    # Layer 2: generator registration, mechanic permissions, params/data/extensions, wording contract.
    try:
        gen = registry.get(template.generator.ref, template.generator.version)
    except KeyError:
        _issue(
            issues,
            "GENERATOR_UNKNOWN",
            "generator",
            "/generator/ref",
            f"Unknown generator {template.generator.ref}@{template.generator.version}.",
            hint="Inspect /api/v1/templates/capabilities for registered generators.",
        )
        return VerificationReport(
            ok=False,
            mode=mode,
            template_id=template.id,
            content_hash=digest,
            snapshots=snaps,
            snapshot_pins=snapshot_pins,
            duration_ms=int((time.monotonic() - started) * 1000),
            issues=issues,
        )

    if template.mechanics.interaction not in gen.allowed_mechanics:
        _issue(
            issues,
            "MECHANIC_DISALLOWED",
            "generator",
            "/mechanics/interaction",
            f"Interaction {template.mechanics.interaction!r} is not allowed by {gen.ref}@{gen.version}.",
            hint=f"Allowed: {', '.join(sorted(gen.allowed_mechanics))}.",
        )
    if template.mechanics.scoring not in gen.allowed_scoring:
        _issue(
            issues,
            "MECHANIC_DISALLOWED",
            "generator",
            "/mechanics/scoring",
            f"Scoring mode {template.mechanics.scoring!r} is not allowed by {gen.ref}@{gen.version}.",
            hint=f"Allowed: {', '.join(sorted(gen.allowed_scoring))}.",
        )

    data_model: BaseModel | None = None
    try:
        data_model = gen.DataModel.model_validate(template.generator.data)
    except ValidationError as exc:
        for err in exc.errors():
            _issue(
                issues, "DATA_INVALID", "generator", f"/generator/data{_pointer(err['loc']).rstrip('/')}", err["msg"]
            )

    try:
        gen.ExtensionsModel.model_validate(template.extensions)
    except ValidationError as exc:
        for err in exc.errors():
            _issue(issues, "DATA_INVALID", "generator", f"/extensions{_pointer(err['loc']).rstrip('/')}", err["msg"])

    base_params: BaseModel | None = None
    step_params: list[BaseModel | None] = []
    for idx, step in enumerate(template.steps):
        merged = {**template.generator.params, **step.params}
        try:
            validated = gen.ParamsModel.model_validate(merged)
            step_params.append(validated)
            if base_params is None:
                base_params = validated
        except ValidationError as exc:
            step_params.append(None)
            for err in exc.errors():
                _issue(
                    issues,
                    "PARAMS_INVALID",
                    "generator",
                    f"/steps/{idx}/params{_pointer(err['loc']).rstrip('/')}",
                    err["msg"],
                    step=idx,
                )

    if base_params is not None and data_model is not None:
        entries = pool_entries(base_params) or (base_params,)
        # A placeholder must be one every entry of a pool offers.
        offered = [gen.placeholders(p, data_model) for p in entries]
        allowed = frozenset(name for name in offered[0] if all(name in other for other in offered))
        _check_wording(template, allowed, issues)

    # Layer 3: cross-system references (curriculum, scales, inputs, Etch manifest, hotspot regions, overlays).
    if base_params is not None and data_model is not None:
        _check_references(template, gen, base_params, data_model, ctx, issues, overlays=overlays)

    # Check adjacent step differentiation even when sweep cannot run.
    for idx in range(1, len(template.steps)):
        if _step_signature(template.steps[idx - 1]) == _step_signature(template.steps[idx]):
            _issue(
                issues,
                "DIST_STEPS_IDENTICAL",
                "distribution",
                f"/steps/{idx}",
                f"Step {idx} is identical to step {idx - 1} in choices, scaffolding, aids, params and traps.",
                step=idx,
            )

    # Layers 4, 5 & 6: multi-seed sweep, scoring soundness, distribution & asset readiness.
    can_sweep = not any(i.stage in ("schema", "generator") and i.severity == "error" for i in issues)
    n_seeds = (PUBLISH_SEEDS if mode == "publish" else DRAFT_SEEDS) if seeds is None else seeds
    step_stats: list[StepStats] = []
    if can_sweep and data_model is not None and n_seeds > 0:
        words = _wordlist_lookup(ctx, template)
        for idx, (step, params_m) in enumerate(zip(template.steps, step_params, strict=True)):
            if params_m is None:
                continue
            step_stats.append(
                _sweep_step(template, gen, params_m, data_model, ctx, idx, step, n_seeds, mode, words, issues)
            )
            _sweep_pool(template, gen, params_m, data_model, ctx, idx, step, n_seeds, mode, words, issues)

    ok = not any(i.severity == "error" for i in issues)
    return VerificationReport(
        ok=ok,
        mode=mode,
        template_id=template.id,
        content_hash=digest,
        snapshots=snaps,
        snapshot_pins=snapshot_pins,
        duration_ms=int((time.monotonic() - started) * 1000),
        steps=step_stats,
        issues=issues,
    )
