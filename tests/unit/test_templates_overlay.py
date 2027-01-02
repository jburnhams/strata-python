"""Unit tests for `strata_python.templates.overlay`, `BuiltClock` / `BuiltOption.clock`, and `OverlayStore`."""

from __future__ import annotations

import datetime
import json
import os
import random
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict
from sqlalchemy import MetaData

import strata_python.db as db
from strata_python import lessons as sl
from strata_python import readaloud
from strata_python.db import guard, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.exercises import Verdict
from strata_python.stories import model as sm
from strata_python.templates import (
    BuiltClock,
    BuiltOption,
    BuiltRound,
    EmptyModel,
    EtchAsset,
    GeneratorRegistry,
    InputBinding,
    OverlayAudio,
    OverlayBinding,
    OverlayMediaRef,
    OverlayProvenance,
    RoundTemplate,
    SkillLink,
    Step,
    VerificationContext,
    Wording,
    bind_overlay,
    check_overlay_eligibility,
    extract_overlay_binding,
    overlay_content_hash,
    overlay_from_lesson,
    overlay_from_story,
    overlay_input_kind,
    overlay_input_kinds,
    overlay_manifest,
    overlay_manifest_hash,
    strip_answer,
    verify_overlay,
    verify_template,
)
from strata_python.templates.overlay import has_forbidden_phrase
from strata_python.templates.store import OverlayStore, TemplateStore, overlay_tables, templates_tables

PG = (
    os.environ.get("STRATA_TEST_PG") == "1"
    or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
    or bool(os.environ.get(guard.TEST_ADMIN_URL))
)
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


def _sample_story(*, status: readaloud.Status = "draft", with_clips: bool = False, extra: bool = True) -> sm.Story:
    s_clips = ("clip-s1",) if with_clips else ()
    sentences = (
        sm.Sentence("s1", "Pip the cat sat on the mat.", words=(sm.WordTiming("Pip", 0.0, 0.3),), clips=s_clips),
        sm.Sentence("s2", "Pip saw a big red hat.", clips=("clip-s2",) if with_clips else ()),
        sm.Sentence("s3", "Pip ran to the park bench.", clips=("clip-s3",) if with_clips else ()),
        sm.Sentence("s4", "Sam the dog felt happy at the pond.", clips=("clip-s4",) if with_clips else ()),
    )
    entities = (
        sm.Entity("pip", "character", "Pip", picture="cat"),
        sm.Entity("sam", "character", "Sam", picture="dog"),
        sm.Entity("hat", "object", "hat", picture="hat"),
        sm.Entity("mat", "object", "mat"),
        sm.Entity("park", "place", "park"),
        sm.Entity("pond", "place", "pond"),
    )
    events = (
        sm.Event("e1", "sat", "s1", actor="pip", object="mat", place="park", caption="Pip sits"),
        sm.Event("e2", "saw", "s2", actor="pip", object="hat", place="park", caption="Pip sees hat"),
        sm.Event("e3", "ran", "s3", actor="pip", place="pond", caption="Pip runs"),
        sm.Event("e4", "smiles", "s4", actor="sam", place="pond", caption="Sam smiles"),
    )
    facts = (
        sm.Fact("f1", "where", "Pip ran to the park.", must_say=("park",), evidence=("s3",), picture="park"),
        sm.Fact("f2", "what", "Pip saw a red hat.", must_say=("red hat",), evidence=("s2",)),
    )
    relations = (
        (sm.Relation("r1", "feeling", "sam", "e4", detail="happy"),)
        if extra
        else (
            sm.Relation("r1", "feeling", "sam", "e4", detail="happy"),
            sm.Relation("r2", "feeling", "sam", "e3", detail="sad"),
        )
    )
    return sm.Story(
        id="pip-at-park",
        title="Pip at the Park",
        level="L0.2",
        status=status,
        sentences=sentences,
        entities=entities,
        events=events,
        facts=facts,
        relations=relations,
        hooks=(sm.Hook("h1", "maths", ("maths.count", "language.listening.story")),),
        seeds=(sm.Seed("f1", ("Pip ran to the shop.",)),),
        questions=(
            sm.Question(
                "q1",
                "detail",
                "detail",
                "Where did Pip run?",
                (sm.Choice("a", "park"), sm.Choice("b", "shop")),
                ("a",),
                ("s3",),
            ),
        ),
    )


def _sample_lesson(
    *,
    status: readaloud.Status = "draft",
    source: str = "curated-source",
    with_clips: bool = False,
    misconception: str | None = "misc.plants",
    ex_picture: str | None = "flower",
) -> sl.Lesson:
    return sl.Lesson(
        id="lesson-plant-parts",
        title="Parts of a Plant",
        level="L0.4",
        status=status,
        skill="science.biology.plant_parts",
        also=("science.biology.common_plants",),
        sentences=(
            readaloud.Sentence("s1", "Roots grow under the soil.", clips=("l-s1",) if with_clips else ()),
            readaloud.Sentence("s2", "Leaves grow on the stem.", clips=("l-s2",) if with_clips else ()),
        ),
        claims=(
            sl.Claim("c1", "part-of", "Roots grow under the soil.", source, ("Roots",), ("s1",)),
            sl.Claim("c2", "part-of", "Leaves grow on the stem.", source, ("Leaves",), ("s2",)),
        ),
        contrasts=(
            sl.Contrast("c1", ("Roots grow on the sky.",), misconception=misconception),
            sl.Contrast("c2", ("Leaves grow under the soil.",)),
        ),
        examples=(
            sl.Example("e1", "c1", "Carrot roots grow under the soil.", shown=False, picture=ex_picture),
            sl.Example("e2", "c2", "Rose leaves grow on the stem.", shown=False),
        ),
    )


def _ctx(*, with_etch: bool = True, with_clips: bool = True) -> VerificationContext:
    assets: dict[str, EtchAsset] | None = None
    if with_etch:
        assets = {
            name: EtchAsset(
                name=name,
                look="early",
                svg_sha256="abc",
                regions=("roots", "stem") if name == "diagram:plant-parts" else (),
            )
            for name in ("cat", "dog", "hat", "park", "flower", "diagram:plant-parts")
        }
    return VerificationContext(
        curriculum_skills=frozenset(
            {
                "language.listening.story",
                "maths.count",
                "maths.calculation.add",
                "science.biology.plant_parts",
                "science.biology.common_plants",
            }
        ),
        curriculum_misconceptions=frozenset({"misc.plants"}),
        input_sources=frozenset({"overlay:story", "overlay:spoken_lesson", "etch"}),
        etch_assets=assets,
        available_clips=frozenset({"clip-s1", "clip-s2", "clip-s3", "clip-s4", "l-s1", "l-s2"}) if with_clips else None,
        snapshots={"curriculum_bundle": "cur-hash-1"},
    )


def _lesson_template(
    *,
    tpl_id: str = "lesson_new",
    role: str = "transfer",
    required_affordances: tuple[str, ...] = ("transfer",),
    skill_mode: str = "overlay_primary",
    dynamic_skills: bool = True,
    input_source: str = "overlay:spoken_lesson",
    extra_ext: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ext: dict[str, Any] = {
        "overlay": {
            "overlay_kind": "spoken_lesson",
            "round_kind": "transfer",
            "required_affordances": list(required_affordances),
            "skill_mode": skill_mode,
            "requires_peer_pool": False,
        }
    }
    if extra_ext is not None:
        ext = extra_ext
    return {
        "schema_version": 1,
        "id": tpl_id,
        "role": role,
        "title": "Lesson New Example",
        "description": "Ask which claim a new example shows.",
        "icon": {"picture": "flower"},
        "area": "science",
        "curriculum": {
            "skills": [],
            "dynamic_skills": dynamic_skills,
            "scales": [],
            "misconceptions": [],
            "transfer_for": [],
        },
        "mechanics": {
            "stimulus": {"stage": "none"},
            "interaction": "audio_respond",
            "scoring": "option_match",
        },
        "inputs": {"lesson": {"source": input_source}},
        "generator": {"ref": "demo.overlay", "version": 1, "params": {}, "data": {}},
        "wording": {"prompt": "Listen, then tap what the example shows."},
        "steps": [{"label": "Two choices", "scaffolding": "supported", "choices": 2}],
        "extensions": ext,
    }


class OverlayExt(BaseModel):
    model_config = ConfigDict(extra="allow")


class OverlayDemoGen:
    ref = "demo.overlay"
    version = 1
    ParamsModel: type[BaseModel] = EmptyModel
    DataModel: type[BaseModel] = EmptyModel
    ExtensionsModel: type[BaseModel] = OverlayExt
    allowed_mechanics = frozenset({"audio_respond"})
    allowed_scoring = frozenset({"option_match"})

    def placeholders(self, params: Any, data: Any) -> frozenset[str]:
        return frozenset()

    def generate(
        self,
        ctx: VerificationContext,
        params: Any,
        data: Any,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        picks = [("a", "Roots"), ("b", "Leaves")]
        right = rng.choice(["a", "b"])
        opts = [
            BuiltOption(
                id=oid,
                label=text,
                word=text,
                correct=oid == right,
                feedback="Yes!" if oid == right else "Try again.",
            )
            for oid, text in picks
        ]
        rng.shuffle(opts)
        return BuiltRound(
            prompt="Listen, then tap what the example shows.",
            options=tuple(opts),
            answer=right,
            key={"right": right},
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ok = response.get("option_id") == key["right"]
        return Verdict(ok, 1.0 if ok else 0.0)


def test_built_clock_and_option_field() -> None:
    clock = BuiltClock(hours=14, minutes=30, numbers="quarters", face="classic", hour12=False, step=5)
    opt = BuiltOption(id="c1", label="half past two", word="half past two", correct=True, clock=clock)
    built = BuiltRound(prompt="Find half past two", options=(opt,), answer="c1", key={"right": "c1"})
    payload = json.dumps(asdict(built))
    assert '"face": "classic"' in payload
    blind = strip_answer(built)
    assert blind["options"][0]["clock"]["hours"] == 14
    assert "correct" not in blind["options"][0]

    # Backward compatibility: clock defaults to None.
    assert BuiltOption(id="c0").clock is None

    for bad in cast(
        "tuple[dict[str, Any], ...]",
        (
            {"hours": -1, "minutes": 0},
            {"hours": True, "minutes": 0},
            {"hours": 1.5, "minutes": 0},
            {"hours": 1, "minutes": 60},
            {"hours": 1, "minutes": False},
            {"hours": 1, "minutes": 2.5},
            {"hours": 1, "minutes": 0, "numbers": "some"},
            {"hours": 1, "minutes": 0, "face": "sundial"},
            {"hours": 1, "minutes": 0, "step": 0},
            {"hours": 1, "minutes": 0, "step": True},
            {"hours": 1, "minutes": 0, "step": 1.5},
        ),
    ):
        with pytest.raises(ValueError, match=r"clock\."):
            BuiltClock(**bad)


def test_overlay_from_story_and_lesson_and_affordances() -> None:
    story_ov = overlay_from_story(_sample_story(status="approved", with_clips=True))
    assert story_ov.status == "live"
    assert story_ov.audio.complete is True
    assert story_ov.audio.timed_sentences == 1
    assert [s.skill for s in story_ov.skills] == ["language.listening.story", "maths.count"]
    assert {m.picture for m in story_ov.media} == {"cat", "dog", "hat", "park"}
    assert {"detail_questions", "sentences", "feelings", "entity-pool", "next-event", "event-pair"} <= set(
        story_ov.affordances
    )
    assert len(overlay_content_hash(story_ov)) == 64

    # Reviewed status mapping and conflicting feelings omit 'feelings' affordance.
    story_rev = overlay_from_story(
        _sample_story(status="reviewed", extra=False),
        skills=(SkillLink(skill="language.listening.story", role="primary"),),
        media=(),
        extensions={"custom": 1},
    )
    assert story_rev.status == "reviewed"
    assert "feelings" not in story_rev.affordances
    assert story_rev.media == ()
    assert story_rev.extensions == {"custom": 1}

    lesson_ov = overlay_from_lesson(_sample_lesson(status="approved", with_clips=True))
    assert lesson_ov.status == "live"
    assert lesson_ov.audio.complete is True
    assert [s.skill for s in lesson_ov.skills] == ["science.biology.plant_parts", "science.biology.common_plants"]
    assert lesson_ov.sentences[0].claims == ("c1",)
    assert lesson_ov.media[0].picture == "flower"
    assert lesson_ov.provenance.sources == ("curated-source",)
    assert {"detail", "truefalse", "gap", "transfer"} <= set(lesson_ov.affordances)

    lesson_custom = overlay_from_lesson(
        _sample_lesson(ex_picture=None),
        media=(OverlayMediaRef(id="d1", picture="diagram:plant-parts", role="diagram", regions=("roots",)),),
        provenance=OverlayProvenance(author="strata-agent", author_run_id="run-7", sources=("curated-source",)),
        extensions={"note": "ok"},
    )
    assert lesson_custom.media[0].role == "diagram"
    assert lesson_custom.provenance.author_run_id == "run-7"
    assert lesson_custom.extensions == {"note": "ok"}

    # Manifest determinism & duplicate guard.
    m = overlay_manifest([lesson_ov, (story_ov, 3)])
    assert list(m) == ["lesson-plant-parts", "pip-at-park"]
    assert m["pip-at-park"]["version"] == 3
    assert len(overlay_manifest_hash(m)) == 64
    with pytest.raises(ValueError, match="Duplicate overlay id"):
        overlay_manifest([lesson_ov, lesson_ov])


def test_binding_and_eligibility_resolution() -> None:
    lesson_ov = overlay_from_lesson(_sample_lesson())
    story_ov = overlay_from_story(_sample_story())
    tpl = RoundTemplate.model_validate(_lesson_template())

    assert overlay_input_kind(tpl) == "spoken_lesson"
    assert extract_overlay_binding(tpl) == OverlayBinding(
        overlay_kind="spoken_lesson", round_kind="transfer", required_affordances=("transfer",)
    )
    bound = bind_overlay(tpl, lesson_ov)
    assert bound.target_skill == "science.biology.plant_parts"
    assert bound.transfer_for == ("science.biology.plant_parts",)
    assert bound.candidate_key == ("lesson_new", "science.biology.plant_parts")
    assert bound.binding_key == ("lesson_new", "lesson-plant-parts", "science.biology.plant_parts")

    # Passing an OverlayBinding object directly in extensions also works.
    tpl_obj = tpl.model_copy(update={"extensions": {"overlay": extract_overlay_binding(tpl)}})
    assert isinstance(extract_overlay_binding(tpl_obj), OverlayBinding)

    # template_primary keeps fixed primary skill and demotes overlay primary to secondary.
    sum_tpl = RoundTemplate.model_validate(
        {
            **_lesson_template(
                tpl_id="story_sum",
                role="practice",
                required_affordances=("event-pair",),
                skill_mode="template_primary",
                dynamic_skills=False,
                input_source="overlay:story",
                extra_ext={
                    "overlay": {
                        "overlay_kind": "story",
                        "round_kind": "sum",
                        "required_affordances": ["event-pair"],
                        "skill_mode": "template_primary",
                    }
                },
            ),
            "curriculum": {
                "skills": [{"skill": "maths.calculation.add", "role": "primary"}],
                "dynamic_skills": False,
            },
        }
    )
    bound_sum = bind_overlay(sum_tpl, story_ov)
    assert bound_sum.target_skill == "maths.calculation.add"
    assert [(s.skill, s.role) for s in bound_sum.skills][:2] == [
        ("maths.calculation.add", "primary"),
        ("language.listening.story", "secondary"),
    ]
    assert bound_sum.candidate_key == ("story_sum", None)

    # Ineligible cases.
    assert not check_overlay_eligibility(tpl, story_ov).eligible
    with pytest.raises(ValueError, match="expects overlay kind"):
        bind_overlay(tpl, story_ov)

    no_order = tpl.model_copy(
        update={
            "extensions": {
                "overlay": {
                    "overlay_kind": "spoken_lesson",
                    "round_kind": "order",
                    "required_affordances": ["order"],
                }
            }
        }
    )
    elig = check_overlay_eligibility(no_order, lesson_ov)
    assert not elig.eligible
    assert elig.missing_affordances == ("order",)

    mismatch_input = tpl.model_copy(update={"inputs": {"x": InputBinding(source="overlay:story")}})
    assert not check_overlay_eligibility(mismatch_input, story_ov).eligible

    plain_tpl = tpl.model_copy(update={"inputs": {"x": InputBinding(source="etch")}, "extensions": {}})
    assert overlay_input_kind(plain_tpl) is None
    assert extract_overlay_binding(plain_tpl) is None
    assert not check_overlay_eligibility(plain_tpl, lesson_ov).eligible
    with pytest.raises(ValueError, match="requires an OverlayBinding"):
        bind_overlay(plain_tpl, lesson_ov)

    input_only = tpl.model_copy(update={"extensions": {}})
    assert check_overlay_eligibility(input_only, lesson_ov).eligible
    assert not check_overlay_eligibility(input_only, story_ov).eligible


def test_verify_overlay_all_paths() -> None:
    ctx = _ctx()
    assert has_forbidden_phrase("A 5-year-old learner") is not None
    assert has_forbidden_phrase("A young learner") is None

    # Schema failure.
    bad_schema = verify_overlay({"overlay_kind": "story", "extra": 1}, ctx)
    assert not bad_schema.ok
    assert any(i.code == "OVERLAY_SCHEMA_INVALID" for i in bad_schema.issues)

    # Clean story & lesson pass draft and publish.
    story_ov = overlay_from_story(_sample_story(with_clips=True))
    assert verify_overlay(story_ov, ctx, mode="draft").ok
    assert verify_overlay(story_ov, ctx, mode="publish").ok

    lesson_ov = overlay_from_lesson(_sample_lesson(with_clips=True))
    assert verify_overlay(lesson_ov, ctx, mode="draft").ok
    assert verify_overlay(lesson_ov, ctx, mode="publish").ok

    # Corrupt story content, affordance mismatch, bad skill, bad picture, missing region, forbidden phrase, missing clips.
    bad_story = story_ov.model_copy(
        update={
            "title": "A 6-year-old story",
            "affordances": ("wrong",),
            "skills": (SkillLink(skill="missing.skill", role="primary"),),
            "media": (
                OverlayMediaRef(id="m1", picture="noto:cat"),
                OverlayMediaRef(id="m2", picture="ghost"),
                OverlayMediaRef(id="m3", picture="diagram:plant-parts", regions=("petal",)),
            ),
            "sentences": (
                story_ov.sentences[0].model_copy(update={"clips": ()}),
                story_ov.sentences[1].model_copy(update={"clips": ("missing-clip",)}),
            ),
            "content": {
                **story_ov.content,
                "hooks": [{"id": "h1", "subject": "maths", "skills": ["missing.hook"]}],
                "entities": [
                    *story_ov.content["entities"],
                    {"id": "x1", "kind": "object", "name": "box", "picture": "ghost2"},
                ],
                "facts": [
                    *story_ov.content["facts"],
                    {"id": "fx", "kind": "what", "text": "Bad fact", "evidence": ["missing_s"], "picture": "ghost3"},
                ],
            },
        }
    )
    rep = verify_overlay(bad_story, ctx, mode="publish")
    assert not rep.ok
    codes = {i.code for i in rep.issues}
    assert {
        "OVERLAY_CONTENT_INVALID",
        "OVERLAY_FORBIDDEN_PHRASE",
        "OVERLAY_AFFORDANCE_MISMATCH",
        "OVERLAY_UNKNOWN_SKILL",
        "OVERLAY_UNKNOWN_PICTURE",
        "OVERLAY_MISSING_REGION",
        "OVERLAY_CLIP_MISSING",
    } <= codes

    # Un-decodable content.
    undec = story_ov.model_copy(update={"content": {"not_a_story": True}})
    assert any(i.code == "OVERLAY_CONTENT_INVALID" for i in verify_overlay(undec, ctx).issues)

    # Lesson errors: unchecked source warning in draft / error in publish, skill mismatch, bad misconception, bad example pic.
    bad_lesson_src = _sample_lesson(
        source="everyday-knowledge (unchecked)", misconception="missing.misc", ex_picture="ghost"
    )
    bad_lesson_ov = overlay_from_lesson(bad_lesson_src).model_copy(
        update={
            "affordances": ("stale",),
            "skills": (
                SkillLink(skill="other.primary", role="primary"),
                SkillLink(skill="missing.sec", role="secondary"),
            ),
        }
    )
    d_rep = verify_overlay(bad_lesson_ov, ctx, mode="draft")
    p_rep = verify_overlay(bad_lesson_ov, ctx, mode="publish")
    assert any(i.code == "OVERLAY_UNCHECKED_SOURCE" and i.severity == "warning" for i in d_rep.issues)
    assert any(i.code == "OVERLAY_UNCHECKED_SOURCE" and i.severity == "error" for i in p_rep.issues)
    assert {"OVERLAY_AFFORDANCE_MISMATCH", "OVERLAY_UNKNOWN_SKILL", "OVERLAY_UNKNOWN_PICTURE"} <= {
        i.code for i in p_rep.issues
    }

    # Also test undecodable lesson and lesson with bad also skill + coverage gap.
    undec_l = lesson_ov.model_copy(update={"content": {"bad": 1}})
    assert any(i.code == "OVERLAY_CONTENT_INVALID" for i in verify_overlay(undec_l, ctx).issues)
    bad_also = overlay_from_lesson(
        sl.Lesson(
            id="l-min",
            title="Min",
            level="L0.1",
            skill="missing.lesson",
            also=("missing.also",),
            sentences=(readaloud.Sentence("s1", "Water is wet."),),
            claims=(sl.Claim("c1", "property", "Water is wet.", "src", ("Water",), ("s1",)),),
        )
    )
    ba_rep = verify_overlay(bad_also, ctx, mode="draft")
    assert any(i.code == "OVERLAY_UNKNOWN_SKILL" for i in ba_rep.issues)
    assert any(i.code == "OVERLAY_COVERAGE_GAP" and i.severity == "warning" for i in ba_rep.issues)

    # No etch_assets skips asset lookup cleanly.
    no_etch = VerificationContext(curriculum_skills=ctx.curriculum_skills)
    clean_no_etch = overlay_from_lesson(_sample_lesson(ex_picture="unlisted"))
    assert verify_overlay(clean_no_etch, no_etch, mode="draft").ok

    # Region check passes when defined on the asset.
    dict_ctx = VerificationContext(
        curriculum_skills=ctx.curriculum_skills,
        etch_assets={"diagram:plant-parts": EtchAsset(name="diagram:plant-parts", regions=("roots",))},
    )
    ov_region_ok = overlay_from_lesson(
        _sample_lesson(ex_picture=None),
        media=(OverlayMediaRef(id="d1", picture="diagram:plant-parts", role="diagram", regions=("roots",)),),
    )
    assert verify_overlay(ov_region_ok, dict_ctx, mode="draft").ok

    # Region check also handles PR #284-style Mapping / dict-list `regions` and `region_ids`.
    class _RichAsset:
        def __init__(self, regions: Any, region_ids: Any = None) -> None:
            self.regions = regions
            if region_ids is not None:
                self.region_ids = region_ids

    for rich in (
        _RichAsset({"roots": {"kind": "rect"}}),
        _RichAsset(({"id": "roots"},)),
        _RichAsset((), region_ids=("roots",)),
    ):
        rich_ctx = VerificationContext(
            curriculum_skills=ctx.curriculum_skills,
            etch_assets=cast("Any", {"diagram:plant-parts": rich}),
        )
        assert verify_overlay(ov_region_ok, rich_ctx, mode="draft").ok

    # Explicit dict payload passed into verify_overlay works identically.
    assert verify_overlay(lesson_ov.model_dump(mode="json"), ctx, mode="draft").ok
    assert verify_overlay(story_ov.model_dump(mode="json"), ctx, mode="draft").ok
    assert OverlayAudio().complete is False

    # Coverage gap warning for a story with an untested fact + non-matching input source.
    min_story = overlay_from_story(
        sm.Story(
            id="s-min",
            title="Min Story",
            level="L0.1",
            sentences=(sm.Sentence("s1", "Pip sat."),),
            facts=(sm.Fact("f1", "who", "Pip sat.", evidence=("s1",)),),
        )
    )
    min_rep = verify_overlay(min_story, ctx, mode="draft")
    assert any(i.code == "OVERLAY_COVERAGE_GAP" and i.severity == "warning" for i in min_rep.issues)
    assert overlay_input_kind(RoundTemplate.model_validate(_lesson_template(input_source="etch"))) is None
    assert (
        check_overlay_eligibility(
            RoundTemplate.model_validate(_lesson_template(extra_ext={})),
            overlay_from_story(_sample_story()),
        ).eligible
        is False
    )


def test_overlay_aware_verify_template() -> None:
    reg = GeneratorRegistry()
    reg.register(OverlayDemoGen())
    ctx = _ctx()
    lesson_ov = overlay_from_lesson(_sample_lesson())
    story_ov = overlay_from_story(_sample_story())

    # Transfer template with dynamic_skills=True passes without static transfer_for!
    tpl = _lesson_template()
    ok_rep = verify_template(tpl, reg, ctx, seeds=20, overlays=[lesson_ov])
    assert ok_rep.ok, ok_rep.issues

    # Bad extensions.overlay schema.
    bad_ext = _lesson_template(extra_ext={"overlay": {"overlay_kind": "bogus"}})
    assert any(i.code == "REF_OVERLAY_KIND_MISMATCH" for i in verify_template(bad_ext, reg, ctx, seeds=0).issues)

    # Input source disagrees with binding kind.
    disagree = _lesson_template(input_source="overlay:story")
    assert any(i.code == "REF_OVERLAY_KIND_MISMATCH" for i in verify_template(disagree, reg, ctx, seeds=0).issues)

    # No overlay of expected kind in pool.
    wrong_pool = verify_template(tpl, reg, ctx, seeds=0, overlays=[story_ov])
    assert any(i.code == "REF_OVERLAY_KIND_MISMATCH" for i in wrong_pool.issues)

    # Overlay of right kind exists, but none satisfies required affordances.
    unmet = verify_template(
        _lesson_template(required_affordances=("order",)),
        reg,
        ctx,
        seeds=0,
        overlays=[lesson_ov],
    )
    assert any(i.code == "REF_OVERLAY_AFFORDANCE_UNMET" for i in unmet.issues)

    # Binding with an input source only (no extensions.overlay) passes for practice when overlay kind matches,
    # and does NOT waive transfer_for on a transfer template without an OverlayBinding.
    input_only = _lesson_template(role="practice", extra_ext={})
    assert verify_template(input_only, reg, ctx, seeds=5, overlays=[lesson_ov]).ok
    transfer_no_binding = _lesson_template(role="transfer", extra_ext={})
    assert any(
        i.code == "REF_TRANSFER_MISMATCH"
        for i in verify_template(transfer_no_binding, reg, ctx, seeds=0, overlays=[lesson_ov]).issues
    )

    # Dynamic transfer template with only an empty-skill overlay cannot resolve transfer_for.
    no_skill_lesson = lesson_ov.model_copy(update={"skills": ()})
    assert any(
        i.code == "REF_TRANSFER_MISMATCH"
        for i in verify_template(tpl, reg, ctx, seeds=0, overlays=[no_skill_lesson]).issues
    )

    # Conflicting overlay input kinds are rejected regardless of dict order, with or without OverlayBinding.
    for pair in (
        {"a": {"source": "overlay:spoken_lesson"}, "b": {"source": "overlay:story"}},
        {"a": {"source": "overlay:story"}, "b": {"source": "overlay:spoken_lesson"}},
    ):
        conflict_with_binding = {**_lesson_template(), "inputs": pair}
        conflict_no_binding = {**_lesson_template(role="practice", extra_ext={}), "inputs": pair}
        assert overlay_input_kinds(RoundTemplate.model_validate(conflict_with_binding)) == ("spoken_lesson", "story")
        assert overlay_input_kind(RoundTemplate.model_validate(conflict_with_binding)) is None
        assert not check_overlay_eligibility(RoundTemplate.model_validate(conflict_with_binding), lesson_ov).eligible
        assert not check_overlay_eligibility(RoundTemplate.model_validate(conflict_no_binding), lesson_ov).eligible
        assert any(
            i.code == "REF_OVERLAY_KIND_MISMATCH" and i.path == "/inputs"
            for i in verify_template(conflict_with_binding, reg, ctx, seeds=0, overlays=[lesson_ov]).issues
        )
        assert any(
            i.code == "REF_OVERLAY_KIND_MISMATCH" and i.path == "/inputs"
            for i in verify_template(conflict_no_binding, reg, ctx, seeds=0, overlays=[lesson_ov]).issues
        )

    # Verify _merge_skills handles duplicate skill between template & overlay, and bind_overlay preserves static transfer_for.
    dup_skill_tpl = RoundTemplate.model_validate(
        {
            **_lesson_template(
                role="practice",
                dynamic_skills=False,
                extra_ext={
                    "overlay": {
                        "overlay_kind": "spoken_lesson",
                        "round_kind": "detail",
                        "required_affordances": ["detail"],
                        "skill_mode": "template_primary",
                    }
                },
            ),
            "curriculum": {
                "skills": [{"skill": "science.biology.plant_parts", "role": "primary"}],
                "dynamic_skills": False,
            },
        }
    )
    bound_dup = bind_overlay(dup_skill_tpl, lesson_ov)
    assert len([s for s in bound_dup.skills if s.skill == "science.biology.plant_parts"]) == 1
    assert bound_dup.transfer_for == ()

    # Verify input_sources check flags unknown overlay input source when not pinned in ctx.
    bad_src_ctx = VerificationContext(
        curriculum_skills=ctx.curriculum_skills,
        input_sources=frozenset({"etch"}),
    )
    assert any(i.code == "REF_UNKNOWN_INPUT" for i in verify_template(tpl, reg, bad_src_ctx, seeds=0).issues)


@pytest.fixture(params=BACKENDS)
def overlay_store(request: pytest.FixtureRequest) -> Iterator[tuple[OverlayStore, TemplateStore]]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    ov_tables = overlay_tables(meta)
    tpl_tables = templates_tables(meta)
    with scratch_database(request.param == "postgres") as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield OverlayStore(engine, ov_tables), TemplateStore(engine, tpl_tables)
        finally:
            engine.dispose()


def test_overlay_store_lifecycle_and_manifest_pinning(overlay_store: tuple[OverlayStore, TemplateStore]) -> None:
    ov_store, tpl_store = overlay_store
    t0 = datetime.datetime(2026, 12, 21, 14, 0, tzinfo=datetime.UTC)
    l1 = overlay_from_lesson(_sample_lesson())
    l2 = l1.model_copy(update={"title": "Parts of a Plant v2"})
    s1 = overlay_from_story(_sample_story())

    v1 = ov_store.save_version(l1, author="strata-agent", author_run_id="run-a", at=t0)
    v2 = ov_store.save_version(l2, author="human", note="revised title", at=t0 + datetime.timedelta(minutes=5))
    ov_store.save_version(s1, author="migration", at=t0)
    assert (v1.version, v2.version) == (1, 2)
    assert v1.content_hash != v2.content_hash
    assert v1.author_run_id == "run-a"
    assert (
        ov_store.save_version(l1, author="strata-agent", author_run_id="run-a").version == 1
    )  # a retried send, after a human's save
    assert ov_store.get_overlay("missing") is None
    assert ov_store.get_version("lesson-plant-parts", 99) is None
    assert [v.version for v in ov_store.list_versions("lesson-plant-parts")] == [1, 2]
    assert [
        o.id
        for o in ov_store.list_overlays(
            overlay_kind="spoken_lesson", status="draft", primary_skill="science.biology.plant_parts"
        )
    ] == ["lesson-plant-parts"]

    with pytest.raises(ValueError, match="has kind 'spoken_lesson'"):
        ov_store.save_version(s1.model_copy(update={"id": "lesson-plant-parts"}))
    with pytest.raises(ValueError, match="no live_version"):
        ov_store.set_status("lesson-plant-parts", "live")
    with pytest.raises(ValueError, match="Overlay status must be one of"):
        ov_store.set_status("lesson-plant-parts", cast("Any", "bogus"))
    with pytest.raises(KeyError, match="Unknown overlay"):
        ov_store.set_status("nope", "reviewed")
    with pytest.raises(KeyError, match="Unknown overlay"):
        ov_store.publish("nope", 1)
    with pytest.raises(KeyError, match="has no version 9"):
        ov_store.publish("lesson-plant-parts", 9)

    reviewed = ov_store.set_status("lesson-plant-parts", "reviewed", note="checked")
    assert reviewed.status == "reviewed"
    live = ov_store.publish("lesson-plant-parts", 2, review_summary={"ok": True}, note="published")
    assert (live.status, live.live_version, live.note) == ("live", 2, "published")
    got_v2 = ov_store.get_version("lesson-plant-parts", 2)
    assert got_v2 is not None
    assert got_v2.review_summary == {"ok": True}

    manifest, digest = ov_store.export_manifest("spoken_lesson")
    assert list(manifest) == ["lesson-plant-parts"]
    assert manifest["lesson-plant-parts"]["version"] == 2
    snap = tpl_store.save_snapshot("overlays:spoken_lesson", digest, {"count": len(manifest)}, manifest, at=t0)
    assert snap.version_hash == digest

    draft_manifest, _ = ov_store.export_manifest("story", status="draft")
    assert list(draft_manifest) == ["pip-at-park"]

    retired = ov_store.set_status("lesson-plant-parts", "retired")
    assert retired.status == "retired"
    with pytest.raises(ValueError, match="retired"):
        ov_store.save_version(l2)
    with pytest.raises(ValueError, match="retired"):
        ov_store.publish("lesson-plant-parts", 2)
    with pytest.raises(ValueError, match="retired"):
        ov_store.set_status("lesson-plant-parts", "draft")


def test_verify_overlay_sentence_reconciliation_and_snapshot_pins() -> None:
    pins_ctx = VerificationContext(
        curriculum_skills=frozenset({"language.listening.story", "science.biology.plant_parts"}),
        input_sources=frozenset({"overlay:story", "overlay:spoken_lesson", "etch"}),
        available_clips=frozenset(),
        snapshots={"etch_manifest": "hash-b"},
        snapshot_pins={"etch_manifest": ("hash-a", "hash-b"), "curriculum_bundle": ("cur-1",)},
    )
    # Schema-error report retains all snapshot_pins.
    bad_rep = verify_overlay({"overlay_kind": "story", "extra": 1}, pins_ctx, mode="publish")
    assert not bad_rep.ok
    assert bad_rep.snapshot_pins == {"etch_manifest": ("hash-a", "hash-b"), "curriculum_bundle": ("cur-1",)}

    # Stripping envelope sentences on a story or lesson without clips still fails both reconciliation and clip check.
    for ov in (
        overlay_from_story(_sample_story(with_clips=False)).model_copy(update={"sentences": ()}),
        overlay_from_lesson(_sample_lesson(with_clips=False)).model_copy(update={"sentences": ()}),
    ):
        rep = verify_overlay(ov, pins_ctx, mode="publish")
        assert not rep.ok
        assert rep.snapshot_pins == {"etch_manifest": ("hash-a", "hash-b"), "curriculum_bundle": ("cur-1",)}
        assert any(i.code == "OVERLAY_CONTENT_INVALID" and i.path == "/sentences" for i in rep.issues)
        assert any(i.code == "OVERLAY_CLIP_MISSING" and i.path.startswith("/content/sentences/") for i in rep.issues)


def test_overlay_store_long_skill_primary_skill_indexing_and_review_summary(
    overlay_store: tuple[OverlayStore, TemplateStore],
) -> None:
    ov_store, _ = overlay_store
    t0 = datetime.datetime(2026, 12, 21, 15, 0, tzinfo=datetime.UTC)
    long_skill = "a" * 150
    base = overlay_from_lesson(_sample_lesson())
    v1_spec = base.model_copy(update={"id": "long-and-order", "skills": (SkillLink(skill=long_skill, role="primary"),)})
    v2_spec = base.model_copy(update={"id": "long-and-order", "skills": (SkillLink(skill="skill.b", role="primary"),)})

    # Persisting & querying primary_skill > 120 chars succeeds.
    ov_store.save_version(v1_spec, at=t0)
    assert [o.id for o in ov_store.list_overlays(primary_skill=long_skill)] == ["long-and-order"]

    # Publish v1, then save v2 draft: primary_skill stays aligned with live v1.
    ov_store.publish("long-and-order", 1, review_summary={"first": True}, at=t0)
    ov_store.save_version(v2_spec, at=t0 + datetime.timedelta(minutes=1))
    live = ov_store.get_overlay("long-and-order")
    assert live is not None
    assert live.primary_skill == long_skill
    assert [o.id for o in ov_store.list_overlays(status="live", primary_skill=long_skill)] == ["long-and-order"]
    assert ov_store.list_overlays(status="live", primary_skill="skill.b") == []

    # Re-publishing v1 with a second summary preserves the first summary.
    ov_store.publish("long-and-order", 1, review_summary={"second": True}, at=t0 + datetime.timedelta(minutes=2))
    got_v1 = ov_store.get_version("long-and-order", 1)
    assert got_v1 is not None
    assert got_v1.review_summary == {"first": True}

    # Unpublishing switches primary_skill to latest v2; re-marking live switches back to live v1.
    draft = ov_store.set_status("long-and-order", "draft", at=t0 + datetime.timedelta(minutes=3))
    assert draft.primary_skill == "skill.b"
    relive = ov_store.set_status("long-and-order", "live", at=t0 + datetime.timedelta(minutes=4))
    assert relive.primary_skill == long_skill

    # Save both versions before publishing v1 yields the same live primary_skill.
    s1 = base.model_copy(update={"id": "save-first", "skills": (SkillLink(skill=long_skill, role="primary"),)})
    s2 = base.model_copy(update={"id": "save-first", "skills": (SkillLink(skill="skill.b", role="primary"),)})
    ov_store.save_version(s1, at=t0)
    ov_store.save_version(s2, at=t0 + datetime.timedelta(minutes=1))
    ov_store.publish("save-first", 1, at=t0 + datetime.timedelta(minutes=2))
    got_sf = ov_store.get_overlay("save-first")
    assert got_sf is not None
    assert got_sf.primary_skill == long_skill


def test_overlay_store_conditional_write_guards(overlay_store: tuple[OverlayStore, TemplateStore]) -> None:
    """Simulated concurrent retirement right before UPDATE must block save_version, publish, and set_status."""
    ov_store, _ = overlay_store
    t0 = datetime.datetime(2026, 12, 21, 15, 30, tzinfo=datetime.UTC)
    ov = overlay_from_lesson(_sample_lesson()).model_copy(update={"id": "race-ov"})
    ov_store.save_version(ov, at=t0)

    class _ZeroRowConn:
        def __init__(self, inner: Any, force_retired: bool) -> None:
            self._inner = inner
            self._force_retired = force_retired
            self._reads = 0

        def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Any:
            if stmt.is_update:

                class _Res:
                    rowcount = 0

                return _Res()
            self._reads += 1
            res = self._inner.execute(stmt, *args, **kwargs)
            if self._force_retired and self._reads >= 2:
                return _RetiredResult(res.first())
            return res

    class _RetiredResult:
        def __init__(self, row: Any) -> None:
            self._row = row

        def first(self) -> Any:
            if self._row is None:
                return None

            class _Proxy:
                def __getattr__(self, name: str) -> Any:
                    if name == "status":
                        return "retired"
                    return getattr(self._r, name)

                def __init__(self, r: Any) -> None:
                    self._r = r

            return _Proxy(self._row)

    class _FakeBegin:
        def __init__(self, real_engine: Any, force_retired: bool) -> None:
            self._cm = real_engine.begin()
            self._force_retired = force_retired

        def __enter__(self) -> Any:
            return _ZeroRowConn(self._cm.__enter__(), self._force_retired)

        def __exit__(self, *exc: Any) -> Any:
            return self._cm.__exit__(*exc)

    class _FakeEngine:
        def __init__(self, real_engine: Any, force_retired: bool) -> None:
            self._real = real_engine
            self._force_retired = force_retired

        def begin(self) -> _FakeBegin:
            return _FakeBegin(self._real, self._force_retired)

    race_store = OverlayStore(cast("Any", _FakeEngine(ov_store.engine, True)), ov_store.t)
    with pytest.raises(ValueError, match="retired"):
        race_store.save_version(ov, at=t0)
    assert len(ov_store.list_versions("race-ov")) == 1
    with pytest.raises(ValueError, match="retired"):
        race_store.publish("race-ov", 1, at=t0)
    with pytest.raises(ValueError, match="retired"):
        race_store.set_status("race-ov", "reviewed", at=t0)

    stale_store = OverlayStore(cast("Any", _FakeEngine(ov_store.engine, False)), ov_store.t)
    with pytest.raises(ValueError, match="changed concurrently"):
        stale_store.save_version(ov, at=t0)
    with pytest.raises(ValueError, match="changed concurrently"):
        stale_store.set_status("race-ov", "reviewed", at=t0)
