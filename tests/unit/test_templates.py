"""Comprehensive tests for `strata_python.templates` (envelope, registry, and six-layer verifier)."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping
from typing import Any

import pytest
from pydantic import BaseModel, Field

from strata_python.exercises import Verdict
from strata_python.templates import (
    BuiltOption,
    BuiltPiece,
    BuiltPlace,
    BuiltRound,
    EmptyModel,
    EtchAsset,
    GeneratorRegistry,
    ManualChoices,
    RoundTemplate,
    SampleResponses,
    Step,
    StepAids,
    TrapResponse,
    VerificationContext,
    WordEntry,
    Wording,
    content_hash,
    strip_answer,
    verify_template,
)
from strata_python.templates.pool import PooledParams


class PickParams(EmptyModel):
    names_mode: str = "told"
    max_tier: int = Field(default=0, ge=0, le=3)
    unshuffled: bool = False
    break_kind: str = ""


class PickData(EmptyModel):
    extra_picture: str | None = None


class PickGen:
    ref = "demo.pick"
    version = 1
    ParamsModel: type[BaseModel] = PickParams
    DataModel: type[BaseModel] = PickData
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"select_one"})
    allowed_scoring = frozenset({"option_match"})

    def placeholders(self, params: Any, data: Any) -> frozenset[str]:
        return frozenset({"word", "label"})

    def picture_refs(self, params: Any, data: Any) -> Iterable[str]:
        if data.extra_picture:
            return (data.extra_picture,)
        return ()

    def expected_cardinality(self, params: Any, data: Any, step: Step) -> int | None:
        return 2 if params.break_kind == "bool_domain" else None

    def generate(
        self,
        ctx: VerificationContext,
        params: Any,
        data: Any,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        if params.break_kind == "crash":
            raise RuntimeError("boom")
        pool = ("cow", "dog", "pig", "cat", "hen", "rat")
        if params.break_kind == "bool_domain":
            pool = ("cow", "dog")
        target = rng.choice(pool)
        wrong_word = rng.choice([w for w in pool if w != target])
        if params.break_kind == "confusable":
            wrong_word = "mouse" if target == "rat" else "bull"
            if target == "rat":
                wrong_word = "mouse"
            else:
                target = "rat"
                wrong_word = "mouse"
        prompt_tpl = wording.prompt if isinstance(wording.prompt, str) else wording.prompt.get("default", "")
        prompt = prompt_tpl.format(word=target, label=target)
        if params.break_kind == "blank":
            prompt = "   "
        if params.break_kind == "unexpanded":
            prompt = "Find {nope}!"
        if params.break_kind == "nondet":
            prompt = f"Find {target} {random.random()}"  # noqa: S311
        pic = "unapproved_thing" if params.break_kind == "bad_pic" else target
        ans_id = f"opt_{target}"
        opts = [
            BuiltOption(
                id=ans_id,
                label=target if params.break_kind != "dup_label" else "same",
                word=target,
                picture=pic,
                correct=True,
                feedback="Yes!" if params.break_kind != "no_feedback" else " ",
            ),
            BuiltOption(
                id=f"opt_{wrong_word}" if params.break_kind != "dup_id" else ans_id,
                label=wrong_word if params.break_kind != "dup_label" else "same",
                word=wrong_word,
                picture="dog",
                correct=params.break_kind == "two_right",
                feedback="Try again.",
                distractor="demo.trap.one" if params.break_kind != "no_trap" else None,
            ),
        ]
        if params.break_kind == "one_opt":
            opts = opts[:1]
        if not params.unshuffled:
            rng.shuffle(opts)
        answer = "wrong_ans" if params.break_kind == "bad_answer" else ans_id
        key = {
            "right": ans_id,
            "wrong_ok": params.break_kind == "accept_wrong",
            "reject_right": params.break_kind == "reject_right",
        }
        return BuiltRound(
            prompt=prompt,
            say=f"Where is the {target}?",
            lead=("Look closely.",),
            pictures=(pic,),
            options=tuple(opts),
            answer=answer,
            done_feedback="Well done!",
            key=key,
            stimulus={"mixes": {"red+blue": "purple"}},
            target_word=target,
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        if key.get("reject_right"):
            return Verdict(False, 0.0)
        if key.get("wrong_ok"):
            return Verdict(True, 1.0)
        return Verdict(
            response.get("option_id") == key["right"], 1.0 if response.get("option_id") == key["right"] else 0.0
        )


class ArrangeGen:
    ref = "demo.arrange"
    version = 1
    ParamsModel: type[BaseModel] = EmptyModel
    DataModel: type[BaseModel] = EmptyModel
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"place_sequence"})
    allowed_scoring = frozenset({"arrangement_match"})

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
        n = rng.randint(1, 5)
        if step.label == "empty":
            return BuiltRound(prompt="Put in order.", pieces=(), places=(), key={"order": [n]})
        if step.label == "dup":
            return BuiltRound(
                prompt="Put in order.",
                pieces=(BuiltPiece(id="p1", picture="cow"), BuiltPiece(id="p1", picture="dog")),
                places=(BuiltPlace(id="s1", takes=("p1",), holds=1, picture="cow"),),
                key={"order": [n]},
            )
        return BuiltRound(
            prompt=f"Order {n}",
            pieces=(BuiltPiece(id=f"p{n}", picture="cow"), BuiltPiece(id="p9", picture="dog")),
            places=(BuiltPlace(id="s1", takes=(f"p{n}",), holds=1, picture="cow"),),
            key={"order": [n]},
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        return SampleResponses(valid=({"order": key["order"]},), invalid=({"order": []},))

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ok = response.get("order") == key["order"]
        return Verdict(ok, 1.0 if ok else 0.0)


class VerifierGen:
    ref = "demo.clock"
    version = 1
    ParamsModel: type[BaseModel] = PickParams
    DataModel: type[BaseModel] = EmptyModel
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"adjust_instrument", "hotspot_tap"})
    allowed_scoring = frozenset({"verifier_check", "capture_only"})

    def placeholders(self, params: Any, data: Any) -> frozenset[str]:
        return frozenset({"time"})

    def generate(
        self,
        ctx: VerificationContext,
        params: Any,
        data: Any,
        wording: Wording,
        step: Step,
        rng: random.Random,
    ) -> BuiltRound:
        h = rng.randint(1, 12)
        return BuiltRound(
            prompt=f"Set {h} o'clock",
            key={} if params.break_kind == "empty_capture" else {"h": h, "m": 0, "mode": params.break_kind},
            target_word=None if params.break_kind == "empty_capture" else str(h),
            trap="demo.trap.hands",
        )

    def sample_responses(self, built: BuiltRound, key: Mapping[str, Any]) -> SampleResponses:
        if key.get("mode") == "no_valid":
            return SampleResponses(valid=(), invalid=(), traps=())
        return SampleResponses(
            valid=({"h": key["h"], "m": 0},),
            invalid=({"h": 99, "m": 99},),
            traps=(TrapResponse({"h": 0, "m": key["h"]}, "clock_hands"),),
        )

    def verify_round(self, built: BuiltRound, key: Mapping[str, Any]) -> Iterable[str]:
        if key.get("mode") == "bad_round":
            return ("puzzle has two solutions",)
        return ()

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        mode = key.get("mode", "")
        if mode == "bad_valid":
            return Verdict(True, 0.5)
        if mode == "bad_invalid" and response.get("h") == 99:
            return Verdict(True, 1.0)
        if mode == "bad_trap" and response.get("h") == 0:
            return Verdict(False, 0.0, reason="wrong_reason")
        if response.get("h") == 0 and response.get("m") == key["h"]:
            return Verdict(False, 0.0, reason="clock_hands")
        ok = response == {"h": key["h"], "m": key["m"]}
        return Verdict(ok, 1.0 if ok else 0.0)


class NoSampleVerifierGen:
    ref = "demo.nosample"
    version = 1
    ParamsModel: type[BaseModel] = EmptyModel
    DataModel: type[BaseModel] = EmptyModel
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"adjust_instrument"})
    allowed_scoring = frozenset({"verifier_check"})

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
        return BuiltRound(prompt=f"Item {rng.randint(1, 5)}", key={"v": 1})

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        return Verdict(True, 1.0)


def _registry() -> GeneratorRegistry:
    reg = GeneratorRegistry()
    for gen in (PickGen(), ArrangeGen(), VerifierGen(), NoSampleVerifierGen()):
        reg.register(gen)
    return reg


def _ctx() -> VerificationContext:
    assets = {
        name: EtchAsset(
            name=name, look="early", svg_sha256="abc", regions=("wales",) if name.startswith("map:") else ()
        )
        for name in ("cow", "dog", "pig", "cat", "hen", "rat", "mouse", "map:uk-countries", "diagram:no-regions")
    }
    words = {
        "taxonomy:learning/picture-words": {
            "rat": WordEntry(id="rat", word="rat", aliases=("rodent",), related_confusables=("mouse",)),
            "mouse": WordEntry(id="mouse", word="mouse", related_confusables=("rat",)),
        }
    }
    return VerificationContext(
        curriculum_skills=frozenset({"english.vocab", "english.wait"}),
        curriculum_misconceptions=frozenset({"demo.trap.one", "demo.trap.missing"}),
        curriculum_scales={"scale.vocab": frozenset({"max_tier"})},
        input_sources=frozenset({"taxonomy:learning/picture-words", "etch", "procedural"}),
        etch_assets=assets,
        wordlists=words,
        available_clips=frozenset({"Where is the cow?", "Where is the dog?", "Look closely."}),
        snapshots={"curriculum_bundle": "hash1"},
    )


def _pick_template(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 1,
        "id": "matching",
        "role": "practice",
        "title": "Matching",
        "description": "Find the named picture.",
        "icon": {"picture": "cow", "look": "early"},
        "area": "words",
        "curriculum": {
            "skills": [{"skill": "english.vocab", "role": "primary"}],
            "scales": [{"scale": "scale.vocab", "param": "max_tier"}],
            "misconceptions": ["demo.trap.one"],
            "transfer_for": [],
        },
        "mechanics": {
            "stimulus": {"stage": "none"},
            "interaction": "select_one",
            "scoring": "option_match",
            "option_renderer": "picture_tile",
        },
        "inputs": {
            "words": {"source": "taxonomy:learning/picture-words"},
            "pictures": {"source": "etch", "look": "early"},
        },
        "generator": {"ref": "demo.pick", "version": 1, "params": {"names_mode": "told"}, "data": {}},
        "wording": {"prompt": "Where is the {word}?", "say": "Where is the {word}?", "lead": ["Look closely."]},
        "steps": [
            {"label": "Easy", "scaffolding": "supported", "choices": 2, "params": {"max_tier": 0}},
            {"label": "Hard", "scaffolding": "independent", "choices": 2, "params": {"max_tier": 1}},
        ],
        "scheduling": {"wait_on_skills": ["english.wait"], "manual_choices": {"min": 2, "max": 4}},
        "extensions": {},
    }
    base.update(overrides)
    return base


def test_registry_and_capabilities():
    reg = _registry()
    with pytest.raises(ValueError, match="already registered"):
        reg.register(PickGen())
    with pytest.raises(KeyError, match="Unknown generator"):
        reg.get("missing.gen", 1)
    caps = reg.capabilities()
    assert len(caps) == 4
    assert any(c["ref"] == "demo.pick" and "params_schema" in c for c in caps)


def test_valid_template_passes_hash_and_strip_answer():
    tpl = RoundTemplate.model_validate(_pick_template())
    assert len(content_hash(tpl)) == 64
    rep = verify_template(tpl, _registry(), _ctx(), seeds=120)
    assert rep.ok, rep.issues
    assert rep.template_id == "matching"
    assert rep.snapshots == {"curriculum_bundle": "hash1"}
    assert rep.snapshot_pins == {"curriculum_bundle": ("hash1",)}
    assert len(rep.steps) == 2
    assert rep.steps[0].distinct_answers >= 3

    built = PickGen().generate(_ctx(), PickParams(), PickData(), tpl.wording, tpl.steps[0], random.Random(1))  # noqa: S311
    blind = strip_answer(built)
    assert "answer" not in blind
    assert "key" not in blind
    assert "done_feedback" not in blind
    assert "mixes" not in blind["stimulus"]
    assert all("correct" not in o and "feedback" not in o for o in blind["options"])


def test_schema_generator_and_wording_errors():
    reg, ctx = _registry(), _ctx()
    bad_schema = verify_template({**_pick_template(), "extra_key": 1}, reg, ctx)
    assert not bad_schema.ok
    assert bad_schema.snapshot_pins == {"curriculum_bundle": ("hash1",)}
    assert any(i.code == "SCHEMA_INVALID" for i in bad_schema.issues)

    with pytest.raises(ValueError, match=r"manual_choices\.min"):
        ManualChoices(min=5, max=2)

    unknown_gen = verify_template(_pick_template(generator={"ref": "nope", "version": 1}), reg, ctx)
    assert unknown_gen.snapshot_pins == {"curriculum_bundle": ("hash1",)}
    assert any(i.code == "GENERATOR_UNKNOWN" for i in unknown_gen.issues)

    disallowed = _pick_template()
    disallowed["mechanics"] = {"stimulus": {}, "interaction": "hotspot_tap", "scoring": "verifier_check"}
    dis_rep = verify_template(disallowed, reg, ctx)
    assert len([i for i in dis_rep.issues if i.code == "MECHANIC_DISALLOWED"]) == 2

    bad_data = _pick_template()
    bad_data["generator"]["data"] = {"unknown": 1}
    bad_data["extensions"] = {"bad": 2}
    bad_data["steps"][0]["params"] = {"max_tier": 99}
    data_rep = verify_template(bad_data, reg, ctx)
    assert {"DATA_INVALID", "PARAMS_INVALID"} <= {i.code for i in data_rep.issues}

    bad_wording = _pick_template(
        wording={
            "prompt": {"default": "A 5-year-old finds {bogus} and {broken"},
            "lead": {"default": ["Line with {bad_lead}"]},
            "say": "",
        }
    )
    word_rep = verify_template(bad_wording, reg, ctx)
    assert {"WORDING_FORBIDDEN_PHRASE", "WORDING_UNKNOWN_PLACEHOLDER"} <= {i.code for i in word_rep.issues}

    syntax_tpl = _pick_template(wording={"prompt": "Unclosed {word"})
    syn_rep = verify_template(syntax_tpl, reg, ctx)
    assert any(i.code == "WORDING_SYNTAX" for i in syn_rep.issues)

    # Context without etch_assets skips asset lookup cleanly.
    no_etch = VerificationContext(
        curriculum_skills=ctx.curriculum_skills,
        curriculum_misconceptions=ctx.curriculum_misconceptions,
        curriculum_scales=ctx.curriculum_scales,
        input_sources=ctx.input_sources,
    )
    assert verify_template(_pick_template(), reg, no_etch, seeds=10).ok


def test_reference_errors_and_hotspot_regions():
    reg, ctx = _registry(), _ctx()
    bad = _pick_template()
    bad["icon"] = {"picture": "noto:cow"}
    bad["curriculum"] = {
        "skills": [{"skill": "missing.skill", "role": "primary"}],
        "scales": [{"scale": "missing.scale", "param": "x"}, {"scale": "scale.vocab", "param": "bad_param"}],
        "misconceptions": ["missing.misc"],
        "transfer_for": ["missing.transfer"],
    }
    bad["inputs"] = {
        "words": {"source": "missing:source"},
        "map": {"source": "etch", "picture": "diagram:no-regions"},
    }
    bad["mechanics"] = {"stimulus": {}, "interaction": "hotspot_tap", "scoring": "verifier_check"}
    bad["generator"] = {"ref": "demo.clock", "version": 1, "params": {}, "data": {}}
    bad["scheduling"] = {"wait_on_skills": ["missing.skill", "missing.wait"]}
    bad["steps"] = [
        {"label": "A", "scaffolding": "supported", "traps": ["missing.trap"]},
        {"label": "A", "scaffolding": "supported", "traps": ["missing.trap"]},
    ]
    rep = verify_template(bad, reg, ctx, seeds=0)
    codes = {i.code for i in rep.issues}
    assert {
        "REF_UNKNOWN_SKILL",
        "REF_TRANSFER_MISMATCH",
        "REF_WAIT_CYCLE",
        "REF_UNKNOWN_SCALE",
        "REF_UNKNOWN_INPUT",
        "REF_UNKNOWN_PICTURE",
        "REF_MISSING_REGIONS",
        "DIST_STEPS_IDENTICAL",
    } <= codes

    # Transfer role without transfer_for + generator picture_refs missing.
    transfer_bad = _pick_template(role="transfer")
    transfer_bad["generator"]["data"] = {"extra_picture": "ghost"}
    rep2 = verify_template(transfer_bad, reg, ctx, seeds=0)
    codes2 = {i.code for i in rep2.issues}
    assert "REF_TRANSFER_MISMATCH" in codes2
    assert "REF_UNKNOWN_PICTURE" in codes2


@pytest.mark.parametrize(
    ("break_kind", "expected_code"),
    [
        ("crash", "SWEEP_CRASH"),
        ("nondet", "SWEEP_NONDETERMINISTIC"),
        ("blank", "SWEEP_BLANK_TEXT"),
        ("unexpanded", "SWEEP_UNEXPANDED_TOKEN"),
        ("bad_pic", "REF_UNKNOWN_PICTURE"),
        ("confusable", "SWEEP_CONFUSABLE_OPTION"),
        ("one_opt", "SWEEP_OPTION_SHAPE"),
        ("dup_id", "SWEEP_OPTION_SHAPE"),
        ("two_right", "SWEEP_OPTION_SHAPE"),
        ("bad_answer", "SWEEP_OPTION_SHAPE"),
        ("dup_label", "SWEEP_OPTION_SHAPE"),
        ("no_feedback", "SWEEP_OPTION_SHAPE"),
        ("reject_right", "SWEEP_CHECK_FAILED"),
        ("accept_wrong", "SWEEP_CHECK_FAILED"),
    ],
)
def test_sweep_detects_option_match_faults(break_kind: str, expected_code: str):
    tpl = _pick_template()
    tpl["steps"] = [{"label": "Only", "scaffolding": "supported", "choices": 2, "params": {"break_kind": break_kind}}]
    rep = verify_template(tpl, _registry(), _ctx(), seeds=10)
    assert not rep.ok
    assert any(i.code == expected_code for i in rep.issues), rep.issues


def test_distribution_hide_cue_and_publish_clips(monkeypatch: pytest.MonkeyPatch):
    reg, ctx = _registry(), _ctx()

    # Boolean domain cardinality 2 passes low-variety check; unshuffled triggers DIST_SLOT_BIAS.
    bool_tpl = _pick_template()
    bool_tpl["steps"] = [
        {
            "label": "Unshuffled",
            "scaffolding": "supported",
            "choices": 2,
            "params": {"break_kind": "bool_domain", "unshuffled": True},
        }
    ]
    rep = verify_template(bool_tpl, reg, ctx, seeds=120)
    codes = {i.code for i in rep.issues}
    assert "DIST_LOW_VARIETY" not in codes
    assert "DIST_SLOT_BIAS" in codes

    # A question about which place a tile is in ("on the right") says so, and is let keep its tiles in order.
    gen = reg.get(bool_tpl["generator"]["ref"], bool_tpl["generator"]["version"])
    monkeypatch.setattr(type(gen), "answer_is_a_place", lambda _self, params: params.unshuffled, raising=False)
    assert "DIST_SLOT_BIAS" not in {i.code for i in verify_template(bool_tpl, reg, ctx, seeds=120).issues}

    # In a pool, one such question does not excuse the tiles of the others.
    class PooledPick(PickParams, PooledParams):
        mark: int = 0

    monkeypatch.setattr(type(gen), "ParamsModel", PooledPick)
    for second, biased in ((False, True), (True, False)):
        pool = [{"unshuffled": True}, {"unshuffled": second, "mark": 1}]
        bool_tpl["steps"][0]["params"] = {"break_kind": "bool_domain", "one_of": pool}
        found = {i.code for i in verify_template(bool_tpl, reg, ctx, seeds=120).issues}
        assert ("DIST_SLOT_BIAS" in found) is biased

    # hide_cue leaks target word in prompt; missing trap is warning in draft, error in publish.
    leak_tpl = _pick_template()
    leak_tpl["steps"] = [
        {
            "label": "Hidden",
            "scaffolding": "independent",
            "choices": 2,
            "aids": StepAids(hide_cue=True).model_dump(),
            "params": {"break_kind": "no_trap"},
            "traps": ["demo.trap.missing"],
        }
    ]
    leak_tpl["scheduling"]["requires_audio_clips"] = True
    draft_rep = verify_template(leak_tpl, reg, ctx, mode="draft", seeds=60)
    assert any(i.code == "SWEEP_ANSWER_LEAK" for i in draft_rep.issues)
    assert any(i.code == "DIST_TRAP_NEVER_FIRES" and i.severity == "warning" for i in draft_rep.issues)
    pub_rep = verify_template(leak_tpl, reg, ctx, mode="publish", seeds=60)
    assert any(i.code == "DIST_TRAP_NEVER_FIRES" and i.severity == "error" for i in pub_rep.issues)
    assert any(i.code == "ASSETS_CLIP_MISSING" for i in pub_rep.issues)


def test_arrangement_verifier_and_capture_scoring_modes():
    reg, ctx = _registry(), _ctx()

    arr = _pick_template(
        id="order_it",
        mechanics={"stimulus": {}, "interaction": "place_sequence", "scoring": "arrangement_match"},
        generator={"ref": "demo.arrange", "version": 1},
        wording={"prompt": "Order items"},
        steps=[{"label": "ok", "scaffolding": "supported"}],
    )
    assert verify_template(arr, reg, ctx, seeds=10).ok
    for bad_label in ("empty", "dup"):
        arr_bad = {**arr, "steps": [{"label": bad_label, "scaffolding": "supported"}]}
        assert any(i.code == "SWEEP_OPTION_SHAPE" for i in verify_template(arr_bad, reg, ctx, seeds=5).issues)

    # verifier_check happy path + failure modes.
    ver = _pick_template(
        id="clock_set",
        mechanics={"stimulus": {}, "interaction": "adjust_instrument", "scoring": "verifier_check"},
        generator={"ref": "demo.clock", "version": 1},
        wording={"prompt": "Set {time}"},
        steps=[{"label": "ok", "scaffolding": "supported"}],
    )
    assert verify_template(ver, reg, ctx, seeds=10).ok
    for bk, code in (
        ("no_valid", "SWEEP_CHECK_FAILED"),
        ("bad_valid", "SWEEP_CHECK_FAILED"),
        ("bad_invalid", "SWEEP_CHECK_FAILED"),
        ("bad_trap", "SWEEP_CHECK_FAILED"),
        ("bad_round", "SWEEP_ROUND_INVALID"),
    ):
        vb = {**ver, "steps": [{"label": bk, "scaffolding": "supported", "params": {"break_kind": bk}}]}
        assert any(i.code == code for i in verify_template(vb, reg, ctx, seeds=5).issues)

    nosample: dict[str, Any] = {
        **ver,
        "generator": {"ref": "demo.nosample", "version": 1, "params": {}},
        "wording": {"prompt": "Do it"},
    }
    assert any(i.code == "SWEEP_CHECK_FAILED" for i in verify_template(nosample, reg, ctx, seeds=5).issues)

    cap_ok: dict[str, Any] = {
        **ver,
        "mechanics": {"stimulus": {}, "interaction": "adjust_instrument", "scoring": "capture_only"},
    }
    assert verify_template(cap_ok, reg, ctx, seeds=5).ok
    cap_bad: dict[str, Any] = {
        **cap_ok,
        "steps": [{"label": "empty", "scaffolding": "supported", "params": {"break_kind": "empty_capture"}}],
    }
    assert any(i.code == "SWEEP_ROUND_INVALID" for i in verify_template(cap_bad, reg, ctx, seeds=5).issues)


def test_step_names_mode_override_controls_confusable_check():
    reg, ctx = _registry(), _ctx()

    # Template default is "unnamed", step overrides to "told" -> confusable check MUST fire.
    tpl_told = _pick_template()
    tpl_told["generator"]["params"] = {"names_mode": "unnamed"}
    tpl_told["steps"] = [
        {
            "label": "Told override",
            "scaffolding": "supported",
            "choices": 2,
            "params": {"names_mode": "told", "break_kind": "confusable"},
        }
    ]
    rep_told = verify_template(tpl_told, reg, ctx, seeds=5)
    assert any(i.code == "SWEEP_CONFUSABLE_OPTION" for i in rep_told.issues)

    # Template default is "told", step overrides to "inferred" -> confusable check MUST NOT fire.
    tpl_inf = _pick_template()
    tpl_inf["generator"]["params"] = {"names_mode": "told"}
    tpl_inf["steps"] = [
        {
            "label": "Inferred override",
            "scaffolding": "supported",
            "choices": 2,
            "params": {"names_mode": "inferred", "break_kind": "confusable"},
        }
    ]
    rep_inf = verify_template(tpl_inf, reg, ctx, seeds=5)
    assert not any(i.code == "SWEEP_CONFUSABLE_OPTION" for i in rep_inf.issues)


def test_sweep_catches_non_json_key_and_rebuild_crash():
    class NonJsonGen:
        ref = "demo.nonjson"
        version = 1
        ParamsModel: type[BaseModel] = EmptyModel
        DataModel: type[BaseModel] = EmptyModel
        ExtensionsModel: type[BaseModel] = EmptyModel
        allowed_mechanics = frozenset({"adjust_instrument"})
        allowed_scoring = frozenset({"capture_only"})

        def placeholders(self, params: Any, data: Any) -> frozenset[str]:
            return frozenset()

        def generate(self, ctx: Any, params: Any, data: Any, wording: Any, step: Any, rng: Any) -> BuiltRound:
            return BuiltRound(prompt="Go", key={"bad": object()})

        def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
            return Verdict(True, 1.0)

    class CrashRebuildGen:
        ref = "demo.crash_rebuild"
        version = 1
        ParamsModel: type[BaseModel] = EmptyModel
        DataModel: type[BaseModel] = EmptyModel
        ExtensionsModel: type[BaseModel] = EmptyModel
        allowed_mechanics = frozenset({"adjust_instrument"})
        allowed_scoring = frozenset({"capture_only"})

        def __init__(self) -> None:
            self.calls = 0

        def placeholders(self, params: Any, data: Any) -> frozenset[str]:
            return frozenset()

        def generate(self, ctx: Any, params: Any, data: Any, wording: Any, step: Any, rng: Any) -> BuiltRound:
            self.calls += 1
            if self.calls % 2 == 0:
                raise RuntimeError("rebuild failed")
            return BuiltRound(prompt="Go", key={"ok": True})

        def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
            return Verdict(True, 1.0)

    reg = GeneratorRegistry()
    reg.register(NonJsonGen())
    reg.register(CrashRebuildGen())
    ctx = _ctx()

    t1 = _pick_template(
        id="non_json",
        mechanics={"stimulus": {}, "interaction": "adjust_instrument", "scoring": "capture_only"},
        generator={"ref": "demo.nonjson", "version": 1},
        wording={"prompt": "Go"},
        steps=[{"label": "Only", "scaffolding": "supported"}],
    )
    r1 = verify_template(t1, reg, ctx, seeds=3)
    assert not r1.ok
    assert any(i.code == "SWEEP_CRASH" and "not JSON-serialisable" in i.message for i in r1.issues)

    t2 = _pick_template(
        id="crash_reb",
        mechanics={"stimulus": {}, "interaction": "adjust_instrument", "scoring": "capture_only"},
        generator={"ref": "demo.crash_rebuild", "version": 1},
        wording={"prompt": "Go"},
        steps=[{"label": "Only", "scaffolding": "supported"}],
    )
    r2 = verify_template(t2, reg, ctx, seeds=3)
    assert not r2.ok
    assert any(i.code == "SWEEP_CRASH" and "Rebuild raised" in i.message for i in r2.issues)
