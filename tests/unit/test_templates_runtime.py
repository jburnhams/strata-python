"""Unit tests for `strata_python.templates.runtime`."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field
from sqlalchemy import MetaData, create_engine

from strata_python.exercises import Verdict
from strata_python.templates import (
    BuiltOption,
    BuiltPiece,
    BuiltPlace,
    BuiltRound,
    EmptyModel,
    GeneratorRegistry,
    RoundTemplate,
    Step,
    StepAids,
    VerificationContext,
    Wording,
    blind_built_round,
    blind_built_round_to_api,
    build_template_round,
    built_round_to_api,
    built_round_to_key,
    candidate_key,
    check_template_response,
    content_hash,
    expand_candidates,
    has_db_templates,
    load_runtime_templates,
    resolve_template_spec,
    snapshots_from_version,
    split_candidate_key,
    templates_from_specs,
    validate_round_bounds,
)
from strata_python.templates.store import TemplateStore, templates_tables


class _PickParams(EmptyModel):
    choices: int = Field(default=2, ge=2, le=6)
    mode: str = "option"


class _PickGen:
    ref = "demo.runtime"
    version = 1
    ParamsModel: type[BaseModel] = _PickParams
    DataModel: type[BaseModel] = EmptyModel
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"select_one", "place_sort", "adjust_instrument"})
    allowed_scoring = frozenset({"option_match", "arrangement_match", "verifier_check"})

    def placeholders(self, params: Any, data: Any) -> frozenset[str]:
        return frozenset({"word"})

    def generate(
        self,
        ctx: VerificationContext,
        params: Any,
        data: Any,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        words = ("cow", "dog", "pig", "cat", "hen", "rat")
        picked = rng.sample(words, params.choices)
        target = picked[0]
        if params.mode == "place":
            return BuiltRound(
                prompt=f"Place {target}",
                pieces=tuple(BuiltPiece(id=w, label=w, word=w, picture=w) for w in picked),
                places=(BuiltPlace(id="slot0", label="slot", word="slot", takes=(target,), holds=1),),
                answer=target,
                done_feedback="Sorted!",
                key={"takes": [target]},
                stimulus={"piece_captions": {target: "cap"}, "mixer": {"palette": ["red"], "mixes": {"a": "b"}}},
            )
        if params.mode == "verifier":
            return BuiltRound(
                prompt=f"Dial {target}",
                answer=target,
                done_feedback="Exact!",
                key={"target": target},
                stimulus={"round": {"legacy_dump": True}, "custom": 1},
            )
        opts = tuple(
            BuiltOption(
                id=f"o_{w}",
                label=w,
                word=w,
                picture=w,
                correct=(w == target),
                feedback="Yes!" if w == target else "No.",
                distractor=None if w == target else "demo.misc.wrong",
                reveal="Look" if w == target else None,
            )
            for w in picked
        )
        return BuiltRound(
            prompt=f"Find {target}",
            say=f"Find {target}",
            lead=("Ready",),
            hear=target,
            pictures=(target,),
            options=opts,
            answer=f"o_{target}",
            done_feedback="Nice!",
            key={"answer": f"o_{target}"},
            stimulus={
                "option_captions": {f"o_{target}": "animal"},
                "option_clocks": {f"o_{target}": {"h": 3, "m": 0}},
                "option_fractions": {f"o_{target}": {"n": 1, "d": 2}},
                "option_drawings": {f"o_{target}": {"shapes": []}},
                "mixer": {"palette": ["blue"], "mixes": {"secret": True}},
                "round": {"nested": "hidden"},
            },
            target_word=target,
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        if "answer" in key:
            ok = response.get("option_id") == key["answer"]
            return Verdict(correct=ok, score=1.0 if ok else 0.0, reason=None if ok else "wrong_opt")
        if "takes" in key:
            ok = response.get("placed") == key["takes"]
            return Verdict(correct=ok, score=1.0 if ok else 0.0, reason=None if ok else "wrong_place")
        ok = response.get("value") == key.get("target")
        return Verdict(correct=ok, score=1.0 if ok else 0.0, reason=None if ok else "wrong_val")


def _make_spec(
    template_id: str = "demo_pick",
    *,
    dynamic_skills: bool = False,
    skills: tuple[dict[str, str], ...] | None = None,
    scoring: str = "option_match",
    interaction: str = "select_one",
    mode: str = "option",
    choices: int | None = 2,
    steps: list[dict[str, Any]] | None = None,
) -> RoundTemplate:
    skill_list = (
        list(skills)
        if skills is not None
        else [{"skill": "demo.skill.a", "role": "primary"}, {"skill": "demo.skill.b", "role": "secondary"}]
    )
    default_steps = [
        {
            "label": "easy",
            "scaffolding": "supported",
            "choices": choices,
            "aids": {"read_aloud": True, "say_on_hover": False},
            "params": {"mode": mode} if mode != "option" else {},
        },
        {
            "label": "hard",
            "scaffolding": "independent",
            "choices": 4 if choices is not None else None,
            "aids": {"read_aloud": False, "say_on_hover": True},
            "params": {"mode": mode} if mode != "option" else {},
        },
    ]
    return RoundTemplate.model_validate(
        {
            "schema_version": 1,
            "id": template_id,
            "role": "practice",
            "title": f"Title {template_id}",
            "description": "Demo runtime template",
            "icon": {"picture": "cow"},
            "area": "words",
            "curriculum": {"skills": skill_list, "dynamic_skills": dynamic_skills},
            "mechanics": {"stimulus": {"stage": "none"}, "interaction": interaction, "scoring": scoring},
            "inputs": {"words": {"source": "procedural"}},
            "generator": {"ref": "demo.runtime", "version": 1, "params": {"mode": mode}},
            "wording": {"prompt": "Find {word}"},
            "steps": steps if steps is not None else default_steps,
        }
    )


def _store(tmp_path: Path) -> tuple[Any, TemplateStore]:
    eng = create_engine(f"sqlite:///{tmp_path / 'rt.sqlite'}")
    meta = MetaData()
    tables = templates_tables(meta)
    meta.create_all(eng)
    return eng, TemplateStore(eng, tables)


def test_candidate_key_helpers() -> None:
    assert candidate_key("lesson_detail") == "lesson_detail"
    assert candidate_key("lesson_detail", "sci.a", dynamic=False) == "lesson_detail"
    assert candidate_key("lesson_detail", None, dynamic=True) == "lesson_detail"
    assert candidate_key("lesson_detail", "sci.a", dynamic=True) == "lesson_detail:sci.a"
    assert split_candidate_key("lesson_detail:sci.a:sub") == ("lesson_detail", "sci.a:sub")
    assert split_candidate_key("matching") == ("matching", None)


def test_runtime_template_metadata_and_expansion() -> None:
    static_spec = _make_spec("static_tpl")
    static_rt = templates_from_specs([static_spec], snapshots={"s": "1"})["static_tpl"]
    assert static_rt.key == "static_tpl"
    assert static_rt.primary_skill == "demo.skill.a"
    assert static_rt.skills == ("demo.skill.a", "demo.skill.b")
    assert static_rt.roles == (("demo.skill.a", "primary"), ("demo.skill.b", "secondary"))
    assert static_rt.transfer_for == ()
    assert static_rt.wait_on_skills == ()
    assert static_rt.role == "practice"
    assert static_rt.title == "Title static_tpl"
    assert static_rt.description == "Demo runtime template"
    assert static_rt.icon_picture == "cow"
    assert static_rt.area == "words"
    assert static_rt.band_override is None
    assert static_rt.requires_audio_clips is False
    assert static_rt.dynamic_skills is False
    assert static_rt.interaction == "select_one"
    assert static_rt.scoring == "option_match"
    assert static_rt.option_renderer is None
    assert static_rt.step_choices(0, 9) == 2
    assert static_rt.step_choices(1, 9) == 4
    assert static_rt.step_choices(99, 9) == 9
    assert static_rt.step_label(0) == "easy"
    assert static_rt.step_label(None) == ""

    no_choice_spec = _make_spec(
        "no_choice",
        choices=None,
        steps=[{"label": "only", "scaffolding": "supported", "choices": None, "aids": StepAids().model_dump()}],
    )
    assert templates_from_specs([no_choice_spec])["no_choice"].step_choices(0, 5) == 5

    empty_skills_spec = _make_spec("empty_skills", skills=())
    empty_rt = templates_from_specs([empty_skills_spec])["empty_skills"]
    assert empty_rt.primary_skill == ""
    assert empty_rt.skills == ()
    assert empty_rt.roles == ()

    dyn_spec = _make_spec("dyn_tpl", dynamic_skills=True)
    dyn_rt = templates_from_specs([dyn_spec])["dyn_tpl"]
    expanded = expand_candidates({"dyn_tpl": dyn_rt, "static_tpl": static_rt})
    assert [c.key for c in expanded] == ["dyn_tpl:demo.skill.a", "dyn_tpl:demo.skill.b", "static_tpl"]
    assert expanded[1].primary_skill == "demo.skill.b"
    assert expanded[1].roles == (("demo.skill.b", "primary"), ("demo.skill.a", "primary"))


def test_load_and_resolve_from_db_and_fallback(tmp_path: Path) -> None:
    eng, store = _store(tmp_path)
    try:
        spec = _make_spec("alpha")
        fb = templates_from_specs([spec], snapshots={"fb": "h0"})
        assert has_db_templates(store) is False
        assert load_runtime_templates(None) == {}
        assert load_runtime_templates(None, fallback=fb) == fb
        assert load_runtime_templates(store, fallback=fb) == fb

        # Empty store falls back in resolve_template_spec; missing ID raises KeyError.
        r_spec, r_ver, _r_hash, r_status, r_snaps = resolve_template_spec(None, "alpha", fallback=fb)
        assert (r_spec.id, r_ver, r_status, r_snaps) == ("alpha", 1, "live", {"fb": "h0"})
        with pytest.raises(KeyError, match="Unknown template"):
            resolve_template_spec(None, "missing", fallback=fb)

        # Persist draft v1 with summary snapshots, then v2 published live.
        v1 = store.save_version(spec, review_summary={"snapshots": {"pinned": "abc"}})
        assert has_db_templates(store) is True
        assert snapshots_from_version(v1, {"other": "x"}) == {"pinned": "abc"}
        v2_spec = _make_spec("alpha", choices=3)
        v2 = store.save_version(v2_spec)
        assert snapshots_from_version(v2, {"other": "x"}) == {"other": "x"}
        store.publish("alpha", v2.version)

        draft_only = _make_spec("beta")
        store.save_version(draft_only)
        retired_spec = _make_spec("gamma")
        store.save_version(retired_spec)
        store.set_status("gamma", "retired")

        loaded_all = load_runtime_templates(store, snapshots={"fallback": "1"})
        assert list(loaded_all) == ["alpha", "beta"]
        assert loaded_all["alpha"].version == 2
        assert loaded_all["alpha"].snapshots == {"fallback": "1"}

        loaded_live = load_runtime_templates(store, include_drafts=False, include_retired=True)
        assert list(loaded_live) == ["alpha", "gamma"]
        assert resolve_template_spec(store, "alpha", version=1)[4] == {"pinned": "abc"}
        with pytest.raises(KeyError, match="no live version"):
            resolve_template_spec(store, "beta", include_draft=False)
        with pytest.raises(KeyError, match="retired"):
            resolve_template_spec(store, "gamma", include_draft=False)
        with pytest.raises(KeyError, match="No version 99"):
            resolve_template_spec(store, "alpha", version=99)

        # Missing version pointer row is skipped cleanly in load_runtime_templates.
        with eng.begin() as conn:
            conn.execute(store.t.versions.delete().where(store.t.versions.c.template_id == "beta"))
        assert "beta" not in load_runtime_templates(store)
    finally:
        eng.dispose()


def test_build_check_blind_and_api_conversion(tmp_path: Path) -> None:
    eng, store = _store(tmp_path)
    reg = GeneratorRegistry()
    reg.register(_PickGen())
    ctx = VerificationContext(snapshots={"snap": "v1"})
    try:
        opt_spec = _make_spec("opt_tpl", mode="option")
        place_spec = _make_spec("place_tpl", mode="place", interaction="place_sort", scoring="arrangement_match")
        ver_spec = _make_spec("ver_tpl", mode="verifier", interaction="adjust_instrument", scoring="verifier_check")
        for s in (opt_spec, place_spec, ver_spec):
            store.save_version(s)

        # level + choices together rejected; out-of-range level rejected.
        with pytest.raises(ValueError, match="not both"):
            build_template_round(store, reg, ctx, "opt_tpl", level=0, choices=3, seed=1)
        with pytest.raises(ValueError, match="out of range"):
            build_template_round(store, reg, ctx, "opt_tpl", level=9, seed=1)

        # Choices override updates merged params and step choices; spec_override skips DB.
        b_opt = build_template_round(store, reg, ctx, "opt_tpl", choices=3, seed=7)
        assert b_opt.choices == 3
        assert len(b_opt.built.options) == 3
        b_override = build_template_round(
            store, reg, ctx, "ignored", spec_override=opt_spec, version=4, level=1, seed=7
        )
        assert (b_override.template_id, b_override.template_version, b_override.content_hash) == (
            "opt_tpl",
            4,
            content_hash(opt_spec),
        )
        assert b_override.level == 1

        # Deterministic check_template_response.
        assert b_opt.built.answer is not None
        assert check_template_response(
            store, reg, ctx, "opt_tpl", choices=3, seed=7, response={"option_id": b_opt.built.answer}
        ).correct
        assert not check_template_response(
            store, reg, ctx, "opt_tpl", choices=3, seed=7, response={"option_id": "nope"}
        ).correct

        # blind_built_round strips answer keys, mixer.mixes, and legacy round dump without mutating stimulus.
        blind = blind_built_round(b_opt.built)
        assert "answer" not in blind
        assert "key" not in blind
        assert "mixes" not in blind["stimulus"]["mixer"]
        assert "round" not in blind["stimulus"]
        assert "mixes" in b_opt.built.stimulus["mixer"]
        assert "round" in b_opt.built.stimulus

        # built_round_to_key and built_round_to_api across all scoring modes.
        opt_key = built_round_to_key(b_opt)
        assert opt_key["kind"] == "choose"
        opt_api = built_round_to_api(b_opt, tries=2)
        assert opt_api.tries == 2
        assert "mixes" not in opt_api.stimulus["mixer"]
        assert "round" not in opt_api.stimulus
        assert any(o.clock == {"h": 3, "m": 0} for o in opt_api.options)
        assert any(o.fraction == {"n": 1, "d": 2} for o in opt_api.options)
        assert any(o.drawing == {"shapes": []} for o in opt_api.options)
        assert any(o.caption == "animal" for o in opt_api.options)

        b_place = build_template_round(store, reg, ctx, "place_tpl", level=0, seed=5)
        assert built_round_to_key(b_place)["kind"] == "place"
        place_api = built_round_to_api(b_place)
        assert len(place_api.pieces) == 2
        assert place_api.places[0].holds == 1

        b_ver = build_template_round(store, reg, ctx, "ver_tpl", level=0, seed=5)
        ver_key = built_round_to_key(b_ver)
        assert ver_key["kind"] == "verifier_check"
        assert built_round_to_api(b_ver).stimulus == {"custom": 1}
        assert blind_built_round(BuiltRound(prompt="Plain", stimulus={}))["stimulus"] == {}

        # Blind HTTP conversion strips answer keys, option correctness/feedback, place rules, and done_feedback.
        blind_opt = blind_built_round_to_api(b_opt, tries=2).model_dump(mode="json")
        assert "answer" not in blind_opt
        assert "done_feedback" not in blind_opt
        assert "mixes" not in blind_opt["stimulus"]["mixer"]
        assert "round" not in blind_opt["stimulus"]
        for opt in blind_opt["options"]:
            assert not ({"correct", "feedback", "distractor", "reveal"} & opt.keys())
        blind_place = blind_built_round_to_api(b_place).model_dump(mode="json")
        for plc in blind_place["places"]:
            assert not ({"takes", "holds"} & plc.keys())

        # Shared bounds validation rejects out-of-range choices and seed.
        with pytest.raises(ValueError, match="choices must be between"):
            validate_round_bounds(choices=5, min_choices=2, max_choices=4)
        with pytest.raises(ValueError, match="seed must be in"):
            validate_round_bounds(seed=10, seed_limit=10)
    finally:
        eng.dispose()
