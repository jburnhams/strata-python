"""Template overlays for stories and spoken lessons: envelope, binding contract, and verifier.

Keeps read-aloud content (`strata_python.stories` and `strata_python.lessons`) separate from reusable `RoundTemplate`
mechanics so learning apps stop cloning one `Mode` enum per `(round_kind, skill)` pair. Pure Pydantic + standard library;
database storage lives in `strata_python.templates.store` (`[db]` extra)."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from strata_python import lessons as _lessons
from strata_python import readaloud as _readaloud
from strata_python.stories import model as _stories_model
from strata_python.stories import rounds as _stories_rounds
from strata_python.templates.model import (
    FORBIDDEN_PHRASES,
    RAW_ICON_PREFIXES,
    RoundTemplate,
    SkillLink,
    TemplateAuthor,
    TemplateStatus,
    VerificationContext,
    VerificationIssue,
    VerificationReport,
    VerifyMode,
    all_snapshot_pins,
    canonical_model_hash,
)

OVERLAY_SCHEMA_VERSION = 1
OVERLAY_KINDS = ("story", "spoken_lesson")
MEDIA_ROLES = ("illustration", "diagram", "map", "scene")
OVERLAY_SKILL_MODES = ("overlay_primary", "template_primary")
OVERLAY_INPUT_PREFIX = "overlay:"
DEFAULT_STORY_SKILL = "language.listening.story"

OverlayKind = Literal["story", "spoken_lesson"]
MediaRole = Literal["illustration", "diagram", "map", "scene"]
OverlaySkillMode = Literal["overlay_primary", "template_primary"]

_WORD_STRIP = ".,!?;:\"'()"


def _empty_dict() -> dict[str, Any]:
    return {}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _word_tokens(text: str) -> set[str]:
    return {w.strip(_WORD_STRIP).lower() for w in text.split() if w.strip(_WORD_STRIP)}


class OverlayWordTiming(_Frozen):
    """Spoken timing for a single word within an overlay sentence clip."""

    word: str = Field(min_length=1)
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class OverlaySentence(_Frozen):
    """One spoken sentence with optional claim links, served clip keys, and word timings."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    paragraph: str = "p1"
    claims: tuple[str, ...] = ()
    clips: tuple[str, ...] = ()
    words: tuple[OverlayWordTiming, ...] = ()


class OverlayMediaRef(_Frozen):
    """Descriptive `strata-etch` picture, diagram, map, or scene reference bound to an overlay."""

    id: str = Field(min_length=1)
    picture: str = Field(min_length=1)
    look: str | None = None
    role: MediaRole = "illustration"
    regions: tuple[str, ...] = ()
    claims: tuple[str, ...] = ()


class OverlayAudio(_Frozen):
    """Audio and clip provenance summary for offline replay and release bundling."""

    voice_id: str | None = None
    manifest_hash: str | None = None
    complete: bool = False
    sentence_count: int = Field(default=0, ge=0)
    timed_sentences: int = Field(default=0, ge=0)


class OverlayProvenance(_Frozen):
    """Source pack, authoring run, and citation provenance for an immutable overlay revision."""

    source_pack: str | None = None
    source_version: int | None = Field(default=None, ge=1)
    upstream_hash: str | None = None
    author: TemplateAuthor = "human"
    author_run_id: str | None = None
    sources: tuple[str, ...] = ()


class TemplateOverlay(_Frozen):
    """Universal validated envelope wrapping a story or spoken-lesson overlay."""

    schema_version: Literal[1] = 1
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$", max_length=120)
    overlay_kind: OverlayKind
    title: str = Field(min_length=1)
    level: str = Field(min_length=1)
    status: TemplateStatus = "draft"
    language: str = Field(default="en-GB", min_length=2)
    theme: str | None = None
    tags: tuple[str, ...] = ()
    sentences: tuple[OverlaySentence, ...] = ()
    skills: tuple[SkillLink, ...] = ()
    media: tuple[OverlayMediaRef, ...] = ()
    affordances: tuple[str, ...] = ()
    content: dict[str, Any] = Field(default_factory=_empty_dict)
    audio: OverlayAudio = Field(default_factory=OverlayAudio)
    provenance: OverlayProvenance = Field(default_factory=OverlayProvenance)
    extensions: dict[str, Any] = Field(default_factory=_empty_dict)


class OverlayBinding(_Frozen):
    """Declares how a reusable `RoundTemplate` consumes a `TemplateOverlay` (stored at `extensions["overlay"]`)."""

    overlay_kind: OverlayKind
    round_kind: str = Field(min_length=1)
    required_affordances: tuple[str, ...] = ()
    skill_mode: OverlaySkillMode = "overlay_primary"
    requires_peer_pool: bool = False


@dataclass(frozen=True)
class OverlayEligibility:
    """Result of testing whether an overlay satisfies a template's kind and affordance requirements."""

    eligible: bool
    missing_affordances: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class BoundTemplateOverlay:
    """Resolved combination of a reusable `RoundTemplate` and a specific `TemplateOverlay`."""

    template_id: str
    overlay_id: str
    overlay_kind: OverlayKind
    round_kind: str
    skills: tuple[SkillLink, ...]
    target_skill: str | None
    transfer_for: tuple[str, ...]
    candidate_key: tuple[str, str | None]
    binding_key: tuple[str, str, str | None]
    requires_peer_pool: bool


def overlay_content_hash(overlay: TemplateOverlay) -> str:
    """SHA-256 hex digest of the canonical JSON representation of a validated `TemplateOverlay`."""
    return canonical_model_hash(overlay)


def _decode_story(content: Mapping[str, Any]) -> _stories_model.Story:
    return cast("_stories_model.Story", _readaloud.decode(_stories_model.Story, content, "content"))


def _decode_lesson(content: Mapping[str, Any]) -> _lessons.Lesson:
    return cast("_lessons.Lesson", _readaloud.decode(_lessons.Lesson, content, "content"))


def _extra_story_affordances(story: _stories_model.Story) -> set[str]:
    """Affordances used by reusable story rounds beyond `stories.rounds.ROUND_TYPES`."""
    tags: set[str] = set()
    if any(len(s.text.split()) >= 3 for s in story.sentences):
        tags.add("sentences")
    if any(
        q.kind == "detail" and len(q.choices) >= 2 and len(q.key) == 1 and q.key[0] in {c.id for c in q.choices}
        for q in story.questions
    ):
        tags.add("detail_questions")

    # Single unambiguous single-word feeling tied to a character entity.
    chars = {e.id for e in story.entities if e.kind == "character"}
    felt: dict[str, set[str]] = {}
    for rel in story.relations:
        word = (rel.detail or "").strip().lower()
        if rel.kind == "feeling" and rel.a in chars and word and " " not in word:
            felt.setdefault(rel.a, set()).add(word)
    if any(len(ws) == 1 for ws in felt.values()):
        tags.add("feelings")

    # At least two named entities of the same kind spoken as whole words in the story.
    said = _word_tokens(" ".join(s.text for s in story.sentences))
    kind_counts: Counter[str] = Counter()
    for ent in story.entities:
        toks = _word_tokens(ent.name)
        if ent.kind in ("object", "character") and toks and toks <= said:
            kind_counts[ent.kind] += 1
    if any(count >= 2 for count in kind_counts.values()):
        tags.add("entity-pool")

    # Next-event round needs a consecutive pair plus at least two distinct distractor captions.
    captions = {(ev.caption or "").strip().lower() for ev in story.events if (ev.caption or "").strip()}
    if len(captions) >= 4:
        tags.add("next-event")
    return tags


def compute_overlay_affordances(overlay_kind: OverlayKind, content: Mapping[str, Any]) -> tuple[str, ...]:
    """Compute sorted unique affordance tags deterministically from an overlay's validated domain payload."""
    if overlay_kind == "story":
        story = _decode_story(content)
        tags = set(_stories_rounds.affordances(story)) | _extra_story_affordances(story)
        return tuple(sorted(tags))
    lesson = _decode_lesson(content)
    return tuple(sorted(k for k, ok in _lessons.support(lesson).items() if ok))


def _map_status(raw_status: str) -> TemplateStatus:
    if raw_status == "approved":
        return "live"
    if raw_status == "reviewed":
        return "reviewed"
    return "draft"


def _build_sentences(
    sentences: tuple[_readaloud.Sentence, ...],
    claims_by_sentence: Mapping[str, list[str]] | None = None,
) -> tuple[OverlaySentence, ...]:
    out: list[OverlaySentence] = []
    for s in sentences:
        claims = tuple(claims_by_sentence.get(s.id, ())) if claims_by_sentence else ()
        words = tuple(OverlayWordTiming(word=w.word, start=w.start, end=w.end) for w in s.words)
        out.append(
            OverlaySentence(id=s.id, text=s.text, paragraph=s.paragraph, claims=claims, clips=s.clips, words=words)
        )
    return tuple(out)


def _audio_summary(
    sentences: tuple[OverlaySentence, ...],
    *,
    voice_id: str | None = None,
    manifest_hash: str | None = None,
) -> OverlayAudio:
    return OverlayAudio(
        voice_id=voice_id,
        manifest_hash=manifest_hash,
        complete=bool(sentences) and all(bool(s.clips) for s in sentences),
        sentence_count=len(sentences),
        timed_sentences=sum(1 for s in sentences if s.words),
    )


def overlay_from_story(
    story: _stories_model.Story,
    *,
    skills: tuple[SkillLink, ...] | None = None,
    media: tuple[OverlayMediaRef, ...] | None = None,
    status: TemplateStatus | None = None,
    provenance: OverlayProvenance | None = None,
    voice_id: str | None = None,
    manifest_hash: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> TemplateOverlay:
    """Wrap a `strata_python.stories.Story` in a validated `TemplateOverlay` envelope."""
    content = _readaloud.encode(story)
    sentences = _build_sentences(story.sentences)
    if skills is None:
        links = [SkillLink(skill=DEFAULT_STORY_SKILL, role="primary")]
        for hook_skill in _stories_rounds.hook_skills(story):
            if hook_skill != DEFAULT_STORY_SKILL:
                links.append(SkillLink(skill=hook_skill, role="secondary"))
        resolved_skills = tuple(links)
    else:
        resolved_skills = skills

    if media is None:
        refs: list[OverlayMediaRef] = []
        seen_pic: set[str] = set()
        for ent in story.entities:
            if ent.picture and ent.picture not in seen_pic:
                seen_pic.add(ent.picture)
                refs.append(OverlayMediaRef(id=f"entity:{ent.id}", picture=ent.picture, role="illustration"))
        for fact in story.facts:
            if fact.picture and fact.picture not in seen_pic:
                seen_pic.add(fact.picture)
                refs.append(OverlayMediaRef(id=f"fact:{fact.id}", picture=fact.picture, role="illustration"))
        resolved_media = tuple(refs)
    else:
        resolved_media = media

    return TemplateOverlay(
        id=story.id,
        overlay_kind="story",
        title=story.title,
        level=story.level,
        status=status if status is not None else _map_status(story.status),
        language=story.language,
        theme=story.theme,
        tags=story.tags,
        sentences=sentences,
        skills=resolved_skills,
        media=resolved_media,
        affordances=compute_overlay_affordances("story", content),
        content=content,
        audio=_audio_summary(sentences, voice_id=voice_id, manifest_hash=manifest_hash),
        provenance=provenance if provenance is not None else OverlayProvenance(),
        extensions=dict(extensions) if extensions is not None else {},
    )


def overlay_from_lesson(
    lesson: _lessons.Lesson,
    *,
    media: tuple[OverlayMediaRef, ...] | None = None,
    status: TemplateStatus | None = None,
    provenance: OverlayProvenance | None = None,
    voice_id: str | None = None,
    manifest_hash: str | None = None,
    extensions: dict[str, Any] | None = None,
) -> TemplateOverlay:
    """Wrap a `strata_python.lessons.Lesson` in a validated `TemplateOverlay` envelope."""
    content = _readaloud.encode(lesson)
    claims_by_sentence: dict[str, list[str]] = {}
    for claim in lesson.claims:
        for sid in claim.evidence:
            claims_by_sentence.setdefault(sid, []).append(claim.id)
    sentences = _build_sentences(lesson.sentences, claims_by_sentence)

    links: list[SkillLink] = []
    if lesson.skill:
        links.append(SkillLink(skill=lesson.skill, role="primary"))
    for sec in lesson.also:
        if sec != lesson.skill:
            links.append(SkillLink(skill=sec, role="secondary"))

    if media is None:
        refs: list[OverlayMediaRef] = []
        seen_pic: set[str] = set()
        for ex in lesson.examples:
            if ex.picture and ex.picture not in seen_pic:
                seen_pic.add(ex.picture)
                refs.append(
                    OverlayMediaRef(id=f"example:{ex.id}", picture=ex.picture, role="illustration", claims=(ex.claim,))
                )
        resolved_media = tuple(refs)
    else:
        resolved_media = media

    sources = tuple(dict.fromkeys(c.source.strip() for c in lesson.claims if c.source.strip()))
    resolved_prov = provenance if provenance is not None else OverlayProvenance(sources=sources)
    return TemplateOverlay(
        id=lesson.id,
        overlay_kind="spoken_lesson",
        title=lesson.title,
        level=lesson.level,
        status=status if status is not None else _map_status(lesson.status),
        language=lesson.language,
        theme=lesson.theme,
        tags=lesson.tags,
        sentences=sentences,
        skills=tuple(links),
        media=resolved_media,
        affordances=compute_overlay_affordances("spoken_lesson", content),
        content=content,
        audio=_audio_summary(sentences, voice_id=voice_id, manifest_hash=manifest_hash),
        provenance=resolved_prov,
        extensions=dict(extensions) if extensions is not None else {},
    )


def overlay_input_kinds(template: RoundTemplate) -> tuple[OverlayKind, ...]:
    """Return all distinct overlay kinds referenced by `template.inputs`, sorted deterministically."""
    kinds: set[OverlayKind] = set()
    for inp in template.inputs.values():
        if inp.source.startswith(OVERLAY_INPUT_PREFIX):
            kind = inp.source[len(OVERLAY_INPUT_PREFIX) :]
            if kind == "story" or kind == "spoken_lesson":
                kinds.add(kind)
    return tuple(sorted(kinds))


def overlay_input_kind(template: RoundTemplate) -> OverlayKind | None:
    """Return the single overlay kind referenced by `template.inputs` (`overlay:story` / `overlay:spoken_lesson`), if any."""
    kinds = overlay_input_kinds(template)
    return kinds[0] if len(kinds) == 1 else None


def extract_overlay_binding(template: RoundTemplate) -> OverlayBinding | None:
    """Validate and return `template.extensions['overlay']` as an `OverlayBinding`, or `None` if absent."""
    raw = template.extensions.get("overlay")
    if raw is None:
        return None
    if isinstance(raw, OverlayBinding):
        return raw
    return OverlayBinding.model_validate(raw)


def check_overlay_eligibility(
    template: RoundTemplate,
    overlay: TemplateOverlay,
    *,
    binding: OverlayBinding | None = None,
) -> OverlayEligibility:
    """Check whether `overlay` satisfies `template`'s overlay kind and required affordances."""
    resolved = binding if binding is not None else extract_overlay_binding(template)
    input_kinds = overlay_input_kinds(template)
    if len(input_kinds) > 1:
        return OverlayEligibility(
            False,
            (),
            f"Template {template.id!r} declares conflicting overlay input kinds: {', '.join(input_kinds)}.",
        )
    input_kind = input_kinds[0] if input_kinds else None
    if resolved is None:
        if input_kind is None:
            return OverlayEligibility(False, (), f"Template {template.id!r} does not declare an overlay binding.")
        if overlay.overlay_kind != input_kind:
            return OverlayEligibility(
                False,
                (),
                f"Template {template.id!r} expects overlay kind {input_kind!r}, got {overlay.overlay_kind!r}.",
            )
        return OverlayEligibility(True)

    if input_kind is not None and input_kind != resolved.overlay_kind:
        return OverlayEligibility(
            False,
            (),
            f"Template input expects {input_kind!r} but binding declares {resolved.overlay_kind!r}.",
        )
    if overlay.overlay_kind != resolved.overlay_kind:
        return OverlayEligibility(
            False,
            (),
            f"Template {template.id!r} expects overlay kind {resolved.overlay_kind!r}, got {overlay.overlay_kind!r}.",
        )
    missing = tuple(sorted(set(resolved.required_affordances) - set(overlay.affordances)))
    if missing:
        return OverlayEligibility(
            False,
            missing,
            f"Overlay {overlay.id!r} lacks required affordances: {', '.join(missing)}.",
        )
    return OverlayEligibility(True)


def _merge_skills(
    template_skills: tuple[SkillLink, ...],
    overlay_skills: tuple[SkillLink, ...],
    skill_mode: OverlaySkillMode,
) -> tuple[SkillLink, ...]:
    ordered: list[SkillLink] = []
    seen: set[str] = set()
    first, second = (
        (overlay_skills, template_skills) if skill_mode == "overlay_primary" else (template_skills, overlay_skills)
    )
    has_primary = False
    for link in first:
        if link.skill in seen:
            continue
        seen.add(link.skill)
        ordered.append(link)
        if link.role == "primary":
            has_primary = True
    for link in second:
        if link.skill in seen:
            continue
        seen.add(link.skill)
        role = "secondary" if link.role == "primary" and has_primary else link.role
        ordered.append(SkillLink(skill=link.skill, role=role))
        if role == "primary":
            has_primary = True
    return tuple(ordered)


def bind_overlay(
    template: RoundTemplate,
    overlay: TemplateOverlay,
    *,
    binding: OverlayBinding | None = None,
) -> BoundTemplateOverlay:
    """Bind a compatible `TemplateOverlay` onto a reusable `RoundTemplate`, resolving skills and keys."""
    resolved = binding if binding is not None else extract_overlay_binding(template)
    if resolved is None:
        raise ValueError(f"Template {template.id!r} requires an OverlayBinding to bind an overlay.")
    check = check_overlay_eligibility(template, overlay, binding=resolved)
    if not check.eligible:
        raise ValueError(check.reason)
    merged_skills = _merge_skills(template.curriculum.skills, overlay.skills, resolved.skill_mode)
    target_skill = next((s.skill for s in merged_skills if s.role == "primary"), None)
    if template.role == "transfer" and template.curriculum.dynamic_skills and target_skill is not None:
        transfer_for: tuple[str, ...] = (target_skill,)
    else:
        transfer_for = template.curriculum.transfer_for
    candidate_key = (template.id, target_skill if template.curriculum.dynamic_skills else None)
    binding_key = (template.id, overlay.id, target_skill)
    return BoundTemplateOverlay(
        template_id=template.id,
        overlay_id=overlay.id,
        overlay_kind=overlay.overlay_kind,
        round_kind=resolved.round_kind,
        skills=merged_skills,
        target_skill=target_skill,
        transfer_for=transfer_for,
        candidate_key=candidate_key,
        binding_key=binding_key,
        requires_peer_pool=resolved.requires_peer_pool,
    )


def overlay_manifest(overlays: Iterable[TemplateOverlay | tuple[TemplateOverlay, int]]) -> dict[str, Any]:
    """Build a deterministic manifest mapping `{overlay_id: {version, content_hash, ...}}` for snapshot pinning."""
    entries: dict[str, dict[str, Any]] = {}
    for item in overlays:
        if isinstance(item, tuple):
            ov, version = item
        else:
            ov, version = item, 1
        if ov.id in entries:
            raise ValueError(f"Duplicate overlay id {ov.id!r} in manifest.")
        entries[ov.id] = {
            "version": int(version),
            "content_hash": overlay_content_hash(ov),
            "overlay_kind": ov.overlay_kind,
            "affordances": list(ov.affordances),
            "skills": [s.model_dump(mode="json") for s in ov.skills],
        }
    return {k: entries[k] for k in sorted(entries)}


def overlay_manifest_hash(manifest: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of a canonical overlay manifest dict."""
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _ov_issue(
    issues: list[VerificationIssue],
    code: str,
    stage: Literal["schema", "generator", "references", "sweep", "distribution", "assets"],
    path: str,
    message: str,
    *,
    severity: Literal["error", "warning"] = "error",
    hint: str = "",
) -> None:
    issues.append(VerificationIssue(code=code, severity=severity, stage=stage, path=path, message=message, hint=hint))


def _asset_region_ids(asset: Any) -> frozenset[str]:
    region_ids = getattr(asset, "region_ids", None)
    if region_ids is not None:
        return frozenset(str(r) for r in region_ids)
    regions = getattr(asset, "regions", ())
    if isinstance(regions, Mapping):
        return frozenset(str(k) for k in cast("Mapping[Any, Any]", regions))
    return frozenset(str(r if isinstance(r, str) else r["id"]) for r in regions)


def _check_overlay_picture(
    name: str,
    path: str,
    ctx: VerificationContext,
    issues: list[VerificationIssue],
    *,
    regions: tuple[str, ...] = (),
) -> None:
    lower = name.strip().lower()
    if lower.startswith(RAW_ICON_PREFIXES):
        _ov_issue(
            issues,
            "OVERLAY_UNKNOWN_PICTURE",
            "references",
            path,
            f"Raw icon-set ID {name!r} is not allowed; use a descriptive strata-etch name.",
            hint="Replace with the concept heading or prefixed `map:`/`diagram:` name.",
        )
        return
    if ctx.etch_assets is None:
        return
    asset = ctx.etch_assets.get(name) or ctx.etch_assets.get(lower)
    if asset is None:
        _ov_issue(
            issues,
            "OVERLAY_UNKNOWN_PICTURE",
            "references",
            path,
            f"Picture {name!r} is missing or unapproved in the pinned etch_manifest.",
            hint="Use an approved descriptive name from etch_manifest or request the asset in strata-etch.",
        )
        return
    if regions:
        known = _asset_region_ids(asset)
        for idx, rid in enumerate(regions):
            if rid not in known:
                _ov_issue(
                    issues,
                    "OVERLAY_MISSING_REGION",
                    "references",
                    f"{path}/regions/{idx}",
                    f"Region {rid!r} is not defined on picture {name!r}.",
                )


def _scan_forbidden_phrases(texts: Iterable[tuple[str, str]], issues: list[VerificationIssue]) -> None:
    for path, text in texts:
        if not text:
            continue
        for pat in FORBIDDEN_PHRASES:
            if pat.search(text):
                _ov_issue(
                    issues,
                    "OVERLAY_FORBIDDEN_PHRASE",
                    "generator",
                    path,
                    f"Overlay text contains disallowed age or personal phrasing matching {pat.pattern!r}.",
                    hint="Use named progression bands and fictional characters without ages or personal details.",
                )
                break


def verify_overlay(
    raw: TemplateOverlay | Mapping[str, Any],
    ctx: VerificationContext,
    *,
    mode: VerifyMode = "draft",
) -> VerificationReport:
    """Verify a `TemplateOverlay` envelope, its domain content, references, affordances, coverage, and audio clips."""
    started = time.monotonic()
    issues: list[VerificationIssue] = []
    snaps = dict(ctx.snapshots)
    pins = all_snapshot_pins(ctx)

    if isinstance(raw, TemplateOverlay):
        overlay = raw
    else:
        try:
            overlay = TemplateOverlay.model_validate(raw)
        except ValidationError as exc:
            for err in exc.errors():
                loc = "/" + "/".join(str(x) for x in err["loc"]) if err["loc"] else "/"
                _ov_issue(issues, "OVERLAY_SCHEMA_INVALID", "schema", loc, err["msg"])
            return VerificationReport(
                ok=False,
                mode=mode,
                snapshots=snaps,
                snapshot_pins=pins,
                duration_ms=int((time.monotonic() - started) * 1000),
                issues=issues,
            )

    digest = overlay_content_hash(overlay)
    texts: list[tuple[str, str]] = [("/title", overlay.title)]
    texts.extend((f"/sentences/{idx}/text", s.text) for idx, s in enumerate(overlay.sentences))
    decoded_sentences: tuple[_readaloud.Sentence, ...] | None = None

    if overlay.overlay_kind == "story":
        try:
            story = _decode_story(overlay.content)
        except _readaloud.ReadAloudError as exc:
            _ov_issue(issues, "OVERLAY_CONTENT_INVALID", "schema", "/content", str(exc))
            story = None
        if story is not None:
            decoded_sentences = story.sentences
            for problem in _stories_model.problems(story):
                _ov_issue(issues, "OVERLAY_CONTENT_INVALID", "schema", "/content", problem)
            texts.extend((f"/content/facts/{i}/text", f.text) for i, f in enumerate(story.facts))
            texts.extend((f"/content/questions/{i}/prompt", q.prompt) for i, q in enumerate(story.questions))
            for i, q in enumerate(story.questions):
                texts.extend((f"/content/questions/{i}/choices/{j}/text", c.text) for j, c in enumerate(q.choices))
            expected = compute_overlay_affordances("story", overlay.content)
            if tuple(sorted(set(overlay.affordances))) != expected:
                _ov_issue(
                    issues,
                    "OVERLAY_AFFORDANCE_MISMATCH",
                    "generator",
                    "/affordances",
                    f"Declared affordances {sorted(set(overlay.affordances))} do not match computed {list(expected)}.",
                    hint="Recompute affordances using `compute_overlay_affordances`.",
                )
            if ctx.curriculum_skills:
                for h_idx, hook in enumerate(story.hooks):
                    for s_idx, sk in enumerate(hook.skills):
                        if sk not in ctx.curriculum_skills:
                            _ov_issue(
                                issues,
                                "OVERLAY_UNKNOWN_SKILL",
                                "references",
                                f"/content/hooks/{h_idx}/skills/{s_idx}",
                                f"Hook skill {sk!r} is not in the pinned curriculum_bundle.",
                            )
            for e_idx, ent in enumerate(story.entities):
                if ent.picture:
                    _check_overlay_picture(ent.picture, f"/content/entities/{e_idx}/picture", ctx, issues)
            for f_idx, fact in enumerate(story.facts):
                if fact.picture:
                    _check_overlay_picture(fact.picture, f"/content/facts/{f_idx}/picture", ctx, issues)
            if not _stories_model.problems(story):
                for cov in _stories_rounds.coverage(story):
                    if cov.problem:
                        _ov_issue(
                            issues,
                            "OVERLAY_COVERAGE_GAP",
                            "distribution",
                            f"/content/facts/{cov.fact}",
                            f"Fact {cov.fact!r}: {cov.problem}.",
                            severity="warning",
                        )
    else:
        try:
            lesson = _decode_lesson(overlay.content)
        except _readaloud.ReadAloudError as exc:
            _ov_issue(issues, "OVERLAY_CONTENT_INVALID", "schema", "/content", str(exc))
            lesson = None
        if lesson is not None:
            decoded_sentences = lesson.sentences
            for problem in _lessons.problems(lesson):
                _ov_issue(issues, "OVERLAY_CONTENT_INVALID", "schema", "/content", problem)
            texts.extend((f"/content/claims/{i}/text", c.text) for i, c in enumerate(lesson.claims))
            texts.extend((f"/content/examples/{i}/text", ex.text) for i, ex in enumerate(lesson.examples))
            expected = compute_overlay_affordances("spoken_lesson", overlay.content)
            if tuple(sorted(set(overlay.affordances))) != expected:
                _ov_issue(
                    issues,
                    "OVERLAY_AFFORDANCE_MISMATCH",
                    "generator",
                    "/affordances",
                    f"Declared affordances {sorted(set(overlay.affordances))} do not match computed {list(expected)}.",
                    hint="Recompute affordances using `compute_overlay_affordances`.",
                )
            env_primary = next((s.skill for s in overlay.skills if s.role == "primary"), None)
            if lesson.skill and env_primary and lesson.skill != env_primary:
                _ov_issue(
                    issues,
                    "OVERLAY_UNKNOWN_SKILL",
                    "references",
                    "/content/skill",
                    f"Lesson skill {lesson.skill!r} disagrees with overlay primary skill {env_primary!r}.",
                    hint="Reconcile legacy pack/content skill aliases onto the canonical skill ID.",
                )
            if ctx.curriculum_skills:
                if lesson.skill and lesson.skill not in ctx.curriculum_skills:
                    _ov_issue(
                        issues,
                        "OVERLAY_UNKNOWN_SKILL",
                        "references",
                        "/content/skill",
                        f"Lesson skill {lesson.skill!r} is not in the pinned curriculum_bundle.",
                    )
                for s_idx, sec in enumerate(lesson.also):
                    if sec not in ctx.curriculum_skills:
                        _ov_issue(
                            issues,
                            "OVERLAY_UNKNOWN_SKILL",
                            "references",
                            f"/content/also/{s_idx}",
                            f"Secondary skill {sec!r} is not in the pinned curriculum_bundle.",
                        )
            if ctx.curriculum_misconceptions:
                for k_idx, contrast in enumerate(lesson.contrasts):
                    if contrast.misconception and contrast.misconception not in ctx.curriculum_misconceptions:
                        _ov_issue(
                            issues,
                            "OVERLAY_UNKNOWN_SKILL",
                            "references",
                            f"/content/contrasts/{k_idx}/misconception",
                            f"Misconception {contrast.misconception!r} is not in the pinned curriculum_bundle.",
                        )
            for ex_idx, ex in enumerate(lesson.examples):
                if ex.picture:
                    _check_overlay_picture(ex.picture, f"/content/examples/{ex_idx}/picture", ctx, issues)
            for c_idx, claim in enumerate(lesson.claims):
                if "unchecked" in claim.source.lower():
                    _ov_issue(
                        issues,
                        "OVERLAY_UNCHECKED_SOURCE",
                        "references",
                        f"/content/claims/{c_idx}/source",
                        f"Claim {claim.id!r} cites unchecked source {claim.source!r}.",
                        severity="error" if mode == "publish" else "warning",
                        hint="Verify the claim against a curated source before publishing.",
                    )
            if not _lessons.problems(lesson):
                for cov in _lessons.coverage(lesson):
                    if cov.problem:
                        _ov_issue(
                            issues,
                            "OVERLAY_COVERAGE_GAP",
                            "distribution",
                            f"/content/claims/{cov.claim}",
                            f"Claim {cov.claim!r}: {cov.problem}.",
                            severity="warning",
                        )

    _scan_forbidden_phrases(texts, issues)

    if ctx.curriculum_skills:
        for idx, link in enumerate(overlay.skills):
            if link.skill not in ctx.curriculum_skills:
                _ov_issue(
                    issues,
                    "OVERLAY_UNKNOWN_SKILL",
                    "references",
                    f"/skills/{idx}/skill",
                    f"Skill {link.skill!r} is not in the pinned curriculum_bundle.",
                )

    for m_idx, media_ref in enumerate(overlay.media):
        _check_overlay_picture(media_ref.picture, f"/media/{m_idx}/picture", ctx, issues, regions=media_ref.regions)

    sentences_match = True
    if decoded_sentences is not None:
        env_sig = [(s.id, s.text, s.clips) for s in overlay.sentences]
        dec_sig = [(s.id, s.text, s.clips) for s in decoded_sentences]
        if env_sig != dec_sig:
            sentences_match = False
            _ov_issue(
                issues,
                "OVERLAY_CONTENT_INVALID",
                "schema",
                "/sentences",
                "Envelope sentences do not match decoded content sentences.",
                hint="Regenerate the envelope with `overlay_from_story()` / `overlay_from_lesson()` so ids, texts, and clips agree.",
            )

    if mode == "publish" and ctx.available_clips is not None:
        clip_checks: list[tuple[str, str, tuple[str, ...]]] = []
        if decoded_sentences is not None:
            base_path = "/sentences" if sentences_match else "/content/sentences"
            for s_idx, sent in enumerate(decoded_sentences):
                clip_checks.append((f"{base_path}/{s_idx}/clips", sent.id, sent.clips))
        if not sentences_match or decoded_sentences is None:
            for s_idx, sent in enumerate(overlay.sentences):
                clip_checks.append((f"/sentences/{s_idx}/clips", sent.id, sent.clips))
        for path, sid, clips in clip_checks:
            if not clips:
                _ov_issue(
                    issues,
                    "OVERLAY_CLIP_MISSING",
                    "assets",
                    path,
                    f"Sentence {sid!r} has no built voice clips.",
                )
            else:
                for c_idx, clip in enumerate(clips):
                    if clip not in ctx.available_clips:
                        _ov_issue(
                            issues,
                            "OVERLAY_CLIP_MISSING",
                            "assets",
                            f"{path}/{c_idx}",
                            f"Voice clip {clip!r} for sentence {sid!r} is missing.",
                        )

    ok = not any(i.severity == "error" for i in issues)
    return VerificationReport(
        ok=ok,
        mode=mode,
        template_id=overlay.id,
        content_hash=digest,
        snapshots=snaps,
        snapshot_pins=pins,
        duration_ms=int((time.monotonic() - started) * 1000),
        issues=issues,
    )


def has_forbidden_phrase(text: str) -> re.Pattern[str] | None:
    """Return the first forbidden age/personal-detail pattern matching `text`, or `None`."""
    for pat in FORBIDDEN_PHRASES:
        if pat.search(text):
            return pat
    return None
