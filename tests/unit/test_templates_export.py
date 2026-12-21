"""Unit tests for `strata_python.templates.export`."""

from __future__ import annotations

import datetime
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field
from sqlalchemy import MetaData, create_engine

from strata_python.exercises import Verdict
from strata_python.stories import model as sm
from strata_python.templates import (
    BuiltOption,
    BuiltRound,
    EmptyModel,
    EtchAsset,
    GeneratorRegistry,
    RoundTemplate,
    Step,
    VerificationContext,
    Wording,
    content_hash,
    export_release_bundle,
    import_release_bundle,
)
from strata_python.templates.overlay import overlay_from_story
from strata_python.templates.store import OverlayStore, TemplateStore, overlay_tables, templates_tables


class _ExpParams(EmptyModel):
    choices: int = Field(default=2, ge=2, le=4)


class _ExpData(EmptyModel):
    extra_pic: str = ""


class _ExpGen:
    ref = "demo.export"
    version = 1
    ParamsModel: type[BaseModel] = _ExpParams
    DataModel: type[BaseModel] = _ExpData
    ExtensionsModel: type[BaseModel] = EmptyModel
    allowed_mechanics = frozenset({"select_one"})
    allowed_scoring = frozenset({"option_match"})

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
        pool = ("cow", "dog", "pig", "cat", "hen", "rat")
        chosen = rng.sample(pool, step.choices or params.choices)
        target = chosen[0]
        rng.shuffle(chosen)
        return BuiltRound(
            prompt=f"Find {target}",
            say=f"Find {target}",
            options=tuple(
                BuiltOption(
                    id=f"o_{w}",
                    label=w,
                    word=w,
                    picture=w,
                    correct=(w == target),
                    feedback="Yes!" if w == target else "No.",
                )
                for w in chosen
            ),
            answer=f"o_{target}",
            key={"answer": f"o_{target}"},
            target_word=target,
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ok = response.get("option_id") == key["answer"]
        return Verdict(correct=ok, score=1.0 if ok else 0.0, reason=None if ok else "wrong")


def _spec(
    template_id: str = "matching",
    *,
    title: str = "Matching",
    requires_clips: bool = False,
) -> RoundTemplate:
    return RoundTemplate.model_validate(
        {
            "schema_version": 1,
            "id": template_id,
            "role": "practice",
            "title": title,
            "description": "Find the named picture",
            "icon": {"picture": "cow"},
            "area": "words",
            "curriculum": {"skills": [{"skill": "skill.vocab", "role": "primary"}]},
            "mechanics": {"stimulus": {"stage": "none"}, "interaction": "select_one", "scoring": "option_match"},
            "inputs": {"map": {"source": "etch", "picture": "map:uk"}},
            "generator": {"ref": "demo.export", "version": 1, "data": {"extra_pic": "dog"}},
            "wording": {"prompt": "Find {word}"},
            "steps": [
                {"label": "2 choices", "scaffolding": "supported", "choices": 2},
                {"label": "3 choices", "scaffolding": "independent", "choices": 3},
            ],
            "scheduling": {"requires_audio_clips": requires_clips},
        }
    )


def _db(tmp_path: Path, name: str) -> tuple[Any, TemplateStore]:
    eng = create_engine(f"sqlite:///{tmp_path / name}")
    meta = MetaData()
    tables = templates_tables(meta)
    meta.create_all(eng)
    return eng, TemplateStore(eng, tables)


def test_export_and_import_release_bundle(tmp_path: Path) -> None:
    src_eng, src_store = _db(tmp_path, "src.sqlite")
    dst_eng, dst_store = _db(tmp_path, "dst.sqlite")
    reg = GeneratorRegistry()
    reg.register(_ExpGen())
    assets = {
        w: EtchAsset(name=w, look="early", svg_sha256=f"sha-{w}")
        for w in ("cow", "dog", "pig", "cat", "hen", "rat", "map:uk")
    }

    def ctx_factory(store: TemplateStore, *, clips: frozenset[str] | None = None) -> VerificationContext:
        snap = store.latest_snapshot("curriculum_bundle")
        skills = frozenset(snap.payload["skills"]) if snap is not None else frozenset()
        return VerificationContext(
            curriculum_skills=skills,
            input_sources=frozenset({"etch"}),
            etch_assets=assets,
            available_clips=clips,
            snapshots={"curriculum_bundle": snap.version_hash} if snap is not None else {},
        )

    try:
        src_store.save_snapshot("curriculum_bundle", "cur-v1", {"count": 1}, {"skills": ["skill.vocab"]})
        v_a = src_store.save_version(_spec("alpha"))
        src_store.publish("alpha", v_a.version)
        v_b = src_store.save_version(_spec("beta"))
        src_store.publish("beta", v_b.version)
        # Draft template is excluded from release export.
        src_store.save_version(_spec("draft_only"))

        # Voice manifest is fail-closed when allowed_voice_lines is omitted.
        clips = {"public line": "clips/pub.wav", "private nickname line": "clips/priv.wav"}
        no_allow = export_release_bundle(src_store, release_id="r0", voice_clips=clips)
        assert no_allow["voice_manifest"] == {}
        assert export_release_bundle(src_store, release_id="r0b")["voice_manifest"] == {}

        naive_ts = datetime.datetime(2026, 12, 21, 12, 0, 0)
        exported = export_release_bundle(
            src_store,
            release_prefix="demo",
            app_version="1.2.3",
            asset_lookup=assets,
            voice_clips=clips,
            allowed_voice_lines={"public line"},
            extra_pictures=lambda spec: [spec.get("generator", {}).get("data", {}).get("extra_pic", ""), ""],
            etch_key_prefix="assets",
            voice_key_prefix="audio",
            created_at=naive_ts,
        )
        assert exported["release_id"] == "demo-20261221T120000Z"
        assert exported["app_version"] == "1.2.3"
        assert len(exported["templates"]) == 2
        assert exported["voice_manifest"] == {"public line": "audio/clips/pub.wav"}
        assert {a["name"] for a in exported["etch_assets"]} == {"cow", "dog", "map:uk"}
        assert next(a for a in exported["etch_assets"] if a["name"] == "cow")["r2_key"] == "assets/cow.svg"

        # Validation guards.
        with pytest.raises(ValueError, match="at least 1"):
            import_release_bundle(dst_store, exported, publish=False, seeds=0)
        with pytest.raises(ValueError, match="required when publish=True"):
            import_release_bundle(dst_store, exported, publish=True)

        # Pre-seed alpha as a draft so import reuses latest without duplicating it, then publishes both.
        dst_store.save_version(_spec("alpha"))
        res = import_release_bundle(
            dst_store,
            exported,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
        )
        assert res == {
            "snapshots": 1,
            "templates": 1,
            "skipped": 1,
            "published": 2,
            "staged": 0,
            "failed": [],
        }
        alpha_row = dst_store.get_template("alpha")
        assert alpha_row is not None
        assert alpha_row.status == "live"
        assert alpha_row.live_version == 1

        # Spoofed/stale content_hash in bundle does NOT cause a duplicate revision when spec is unchanged.
        spoofed = {
            **exported,
            "templates": [{**exported["templates"][0], "content_hash": "tampered"}, exported["templates"][1]],
        }
        reimp = import_release_bundle(
            dst_store,
            spoofed,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
        )
        assert reimp == {"snapshots": 1, "templates": 0, "skipped": 2, "published": 0, "staged": 0, "failed": []}

        # Draft B after live A: re-importing A leaves both live and latest pointers untouched.
        draft_b = dst_store.save_version(_spec("alpha", title="Draft B"))
        reimp2 = import_release_bundle(
            dst_store,
            exported,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
        )
        assert reimp2["templates"] == 0
        assert reimp2["skipped"] == 2
        alpha_after = dst_store.get_template("alpha")
        assert alpha_after is not None
        assert (alpha_after.live_version, alpha_after.latest_version) == (1, draft_b.version)

        # Updating spec creates a new revision and promotes it.
        updated_spec = _spec("alpha", title="Matching v3")
        updated_bundle = {
            "input_snapshots": exported["input_snapshots"],
            "templates": [{"spec": updated_spec.model_dump(mode="json"), "content_hash": content_hash(updated_spec)}],
        }
        upd = import_release_bundle(
            dst_store,
            updated_bundle,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
        )
        assert upd["templates"] == 1
        assert upd["published"] == 1
        alpha_v3 = dst_store.get_template("alpha")
        assert alpha_v3 is not None
        assert alpha_v3.live_version == 3

        # Stage-only import (publish=False) keeps template unpublished.
        stage_spec = _spec("staged_tpl")
        staged = import_release_bundle(
            dst_store,
            {
                "input_snapshots": exported["input_snapshots"],
                "templates": [{"spec": stage_spec.model_dump(mode="json")}],
            },
            publish=False,
        )
        assert staged == {"snapshots": 1, "templates": 1, "skipped": 0, "published": 0, "staged": 1, "failed": []}
        assert dst_store.get_template("staged_tpl") is not None
        assert dst_store.get_template("staged_tpl").live_version is None  # type: ignore[union-attr]

        # Failed destination publish verification leaves template staged and listed in `failed`.
        bad_clips = _spec("needs_clips", requires_clips=True)
        failed = import_release_bundle(
            dst_store,
            {
                "input_snapshots": exported["input_snapshots"],
                "templates": [{"spec": bad_clips.model_dump(mode="json")}],
            },
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store, clips=frozenset()),
            seeds=5,
        )
        assert failed["staged"] == 1
        assert failed["published"] == 0
        assert failed["failed"] == ["needs_clips"]
        nc = dst_store.get_template("needs_clips")
        assert nc is not None
        assert nc.live_version is None

        # Retired destination template does not abort import mid-loop; healthy templates still import.
        ret_v1 = dst_store.save_version(_spec("retired_dst", title="Old"))
        assert ret_v1.version == 1
        dst_store.set_status("retired_dst", "retired")
        ret_bundle = {
            "input_snapshots": exported["input_snapshots"],
            "templates": [
                {"spec": _spec("retired_dst", title="New").model_dump(mode="json")},
                {"spec": _spec("after_retired").model_dump(mode="json")},
            ],
        }
        ret_res = import_release_bundle(dst_store, ret_bundle, publish=False)
        assert ret_res["templates"] == 1
        assert ret_res["failed"] == ["retired_dst"]
        assert dst_store.get_template("after_retired") is not None

        # Optional snapshot_validator rejects tampered snapshot hashes before storing.
        def _reject_bad(source: str, version_hash: str, meta: Mapping[str, Any], payload: Any) -> None:
            if version_hash == "bad-hash":
                raise ValueError(f"hash mismatch for {source}")

        with pytest.raises(ValueError, match="hash mismatch"):
            import_release_bundle(
                dst_store,
                {"input_snapshots": {"curriculum_bundle": {"version_hash": "bad-hash", "meta": {}, "payload": {}}}},
                snapshot_validator=_reject_bad,
                publish=False,
            )
        assert dst_store.get_snapshot("curriculum_bundle", "bad-hash") is None
    finally:
        src_eng.dispose()
        dst_eng.dispose()


def _overlay(oid: str, *, title: str = "Pip", status: str = "draft") -> Any:
    story = sm.Story(
        id=oid,
        title=title,
        level="L0.2",
        status="approved" if status == "live" else "draft",
        sentences=(
            sm.Sentence("s1", "Pip the cat sat on the mat."),
            sm.Sentence("s2", "Pip saw a red hat."),
        ),
        entities=(
            sm.Entity("pip", "character", "Pip", picture="cat"),
            sm.Entity("hat", "object", "hat", picture="hat"),
        ),
        events=(
            sm.Event("e1", "sat", "s1", actor="pip", caption="Pip sits"),
            sm.Event("e2", "saw", "s2", actor="pip", object="hat", caption="Pip sees hat"),
        ),
        facts=(sm.Fact("f1", "what", "Pip saw a red hat.", must_say=("red hat",), evidence=("s2",)),),
        relations=(),
        hooks=(),
        seeds=(),
        questions=(),
    )
    return overlay_from_story(story)


def _db_with_overlays(tmp_path: Path, name: str) -> tuple[Any, TemplateStore, OverlayStore]:
    eng = create_engine(f"sqlite:///{tmp_path / name}")
    meta = MetaData()
    t_tables = templates_tables(meta)
    o_tables = overlay_tables(meta)
    meta.create_all(eng)
    return eng, TemplateStore(eng, t_tables), OverlayStore(eng, o_tables)


def test_export_and_import_include_drafts_and_overlays(tmp_path: Path) -> None:
    src_eng, src_store, src_ov = _db_with_overlays(tmp_path, "src.sqlite")
    dst_eng, dst_store, dst_ov = _db_with_overlays(tmp_path, "dst.sqlite")
    reg = GeneratorRegistry()
    reg.register(_ExpGen())
    assets = {
        w: EtchAsset(name=w, look="early", svg_sha256=f"sha-{w}")
        for w in ("cow", "dog", "pig", "cat", "hen", "rat", "map:uk")
    }

    def ctx_factory(store: TemplateStore) -> VerificationContext:
        snap = store.latest_snapshot("curriculum_bundle")
        skills: frozenset[str] = frozenset(str(s) for s in snap.payload["skills"]) if snap is not None else frozenset()
        return VerificationContext(
            curriculum_skills=skills,
            input_sources=frozenset({"etch"}),
            etch_assets=assets,
            snapshots={"curriculum_bundle": snap.version_hash} if snap is not None else {},
        )

    try:
        src_store.save_snapshot("curriculum_bundle", "cur-v1", {"count": 1}, {"skills": ["skill.vocab"]})
        v_live = src_store.save_version(_spec("live_tpl", title="Live v1"))
        src_store.publish("live_tpl", v_live.version)
        src_store.save_version(_spec("live_tpl", title="Draft v2"))
        src_store.save_version(_spec("draft_tpl", title="Draft only"))
        src_store.save_version(_spec("rev_tpl", title="Reviewed only"))
        src_store.set_status("rev_tpl", "reviewed")
        src_store.save_version(_spec("ret_tpl", title="Retired"))
        src_store.set_status("ret_tpl", "retired")

        ov_live_v1 = src_ov.save_version(_overlay("ov-live", title="Live story", status="live"))
        src_ov.publish("ov-live", ov_live_v1.version)
        src_ov.save_version(_overlay("ov-live", title="Draft story v2"))
        src_ov.save_version(_overlay("ov-draft", title="Draft story"))
        src_ov.save_version(_overlay("ov-rev", title="Reviewed story"))
        src_ov.set_status("ov-rev", "reviewed")
        src_ov.save_version(_overlay("ov-ret", title="Retired story"))
        src_ov.set_status("ov-ret", "retired")

        # Default export (include_drafts=False) keeps only live templates and live overlays.
        live_only = export_release_bundle(src_store, release_id="r-live", overlay_store=src_ov)
        assert [t["template_id"] for t in live_only["templates"]] == ["live_tpl"]
        assert "status" not in live_only["templates"][0]
        assert [o["id"] for o in live_only["overlays"]] == ["ov-live"]
        assert "status" not in live_only["overlays"][0]

        # Full export (include_drafts=True) includes live, reviewed, and draft (no retired).
        full = export_release_bundle(
            src_store,
            release_id="r-full",
            asset_lookup=assets,
            include_drafts=True,
            overlay_store=src_ov,
            extra_pictures=lambda spec: [spec.get("generator", {}).get("data", {}).get("extra_pic", "")],
        )
        assert [t["template_id"] for t in full["templates"]] == ["draft_tpl", "live_tpl", "rev_tpl"]
        assert [o["id"] for o in full["overlays"]] == ["ov-draft", "ov-live", "ov-rev"]
        assert {a["name"] for a in full["etch_assets"]} == {"cow", "dog", "map:uk"}

        # Import into fresh DB preserves statuses and never auto-publishes drafts or reviewed entries.
        verify_calls: list[str] = []

        def _custom_verify(spec: RoundTemplate, r: GeneratorRegistry, c: VerificationContext, s: int | None) -> Any:
            from strata_python.templates import verify_template

            verify_calls.append(spec.id)
            return verify_template(spec, r, c, mode="publish", seeds=s)

        imported = import_release_bundle(
            dst_store,
            full,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
            publish=True,
            overlay_store=dst_ov,
            verify_fn=_custom_verify,
        )
        assert verify_calls == ["live_tpl"]
        assert imported["published"] == 1
        assert imported["staged"] == 2
        assert imported["templates"] == 4
        assert imported["failed"] == []
        assert imported["overlays"] == 4
        assert imported["overlays_published"] == 1
        assert imported["overlays_staged"] == 2
        assert imported["overlays_failed"] == []

        live_row = dst_store.get_template("live_tpl")
        draft_row = dst_store.get_template("draft_tpl")
        rev_row = dst_store.get_template("rev_tpl")
        assert live_row is not None
        assert (live_row.status, live_row.live_version, live_row.latest_version) == (
            "live",
            1,
            2,
        )
        assert draft_row is not None
        assert (draft_row.status, draft_row.live_version, draft_row.latest_version) == (
            "draft",
            None,
            1,
        )
        assert rev_row is not None
        assert (rev_row.status, rev_row.live_version, rev_row.latest_version) == (
            "reviewed",
            None,
            1,
        )

        ov_live_row = dst_ov.get_overlay("ov-live")
        ov_draft_row = dst_ov.get_overlay("ov-draft")
        ov_rev_row = dst_ov.get_overlay("ov-rev")
        assert ov_live_row is not None
        assert (
            ov_live_row.status,
            ov_live_row.live_version,
            ov_live_row.latest_version,
        ) == ("live", 1, 2)
        assert ov_draft_row is not None
        assert (
            ov_draft_row.status,
            ov_draft_row.live_version,
            ov_draft_row.latest_version,
        ) == ("draft", None, 1)
        assert ov_rev_row is not None
        assert (ov_rev_row.status, ov_rev_row.live_version, ov_rev_row.latest_version) == (
            "reviewed",
            None,
            1,
        )

        # Re-import is completely idempotent.
        again = import_release_bundle(
            dst_store,
            full,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
            publish=True,
            overlay_store=dst_ov,
        )
        assert again["templates"] == 0
        assert again["skipped"] == 4
        assert again["published"] == 0
        assert again["overlays"] == 0
        assert again["overlays_skipped"] == 4
        assert again["overlays_published"] == 0

        # Draft-only bundle with publish=True does not require registry or context_factory.
        draft_only_bundle = {
            "templates": [{"spec": _spec("no_reg_draft").model_dump(mode="json"), "status": "draft"}],
            # Legacy overlay entry omitting status stays draft even when publish=True.
            "overlays": [{"spec": _overlay("legacy-ov", title="Legacy").model_dump(mode="json")}],
        }
        dr = import_release_bundle(dst_store, draft_only_bundle, publish=True, overlay_store=dst_ov)
        assert dr["templates"] == 1
        assert dr["published"] == 0
        assert dr["staged"] == 1
        assert dr["overlays"] == 1
        assert dr["overlays_published"] == 0
        assert dr["overlays_staged"] == 1
        legacy_ov_row = dst_ov.get_overlay("legacy-ov")
        assert legacy_ov_row is not None
        assert legacy_ov_row.status == "draft"
        assert legacy_ov_row.live_version is None

        # Existing draft template/overlay upgraded to reviewed; retired destination reported without aborting.
        dst_ov.save_version(_overlay("ov-retired-dst", title="Old"))
        dst_ov.set_status("ov-retired-dst", "retired")
        upgrade_bundle = {
            "templates": [{"spec": _spec("no_reg_draft").model_dump(mode="json"), "status": "reviewed"}],
            "overlays": [
                {"spec": _overlay("ov-retired-dst", title="New").model_dump(mode="json"), "status": "draft"},
                {"spec": _overlay("legacy-ov", title="Legacy").model_dump(mode="json"), "status": "reviewed"},
            ],
        }
        up = import_release_bundle(dst_store, upgrade_bundle, publish=False, overlay_store=dst_ov)
        assert up["skipped"] == 1
        no_reg_row = dst_store.get_template("no_reg_draft")
        assert no_reg_row is not None
        assert no_reg_row.status == "reviewed"
        assert up["overlays_failed"] == ["ov-retired-dst"]
        assert up["overlays_skipped"] == 1
        leg_after = dst_ov.get_overlay("legacy-ov")
        assert leg_after is not None
        assert leg_after.status == "reviewed"

        # Invalid status values raise ValueError without writing earlier entries in the same bundle.
        with pytest.raises(ValueError, match="Unsupported template status"):
            import_release_bundle(
                dst_store,
                {
                    "templates": [
                        {"spec": _spec("should_not_write").model_dump(mode="json"), "status": "draft"},
                        {"spec": _spec("bad_st").model_dump(mode="json"), "status": "retired"},
                    ]
                },
                publish=False,
            )
        assert dst_store.get_template("should_not_write") is None
        with pytest.raises(ValueError, match="Unsupported overlay status"):
            import_release_bundle(
                dst_store,
                {
                    "overlays": [
                        {"spec": _overlay("should-not-write").model_dump(mode="json"), "status": "draft"},
                        {"spec": _overlay("bad-ov-st").model_dump(mode="json"), "status": "retired"},
                    ]
                },
                publish=False,
                overlay_store=dst_ov,
            )
        assert dst_ov.get_overlay("should-not-write") is None

        # Demoted destination template/overlay whose live_version already matches is skipped (not re-published).
        dst_store.set_status("live_tpl", "draft")
        dst_ov.set_status("ov-live", "draft")
        demoted = import_release_bundle(
            dst_store,
            full,
            registry=reg,
            context_factory=lambda: ctx_factory(dst_store),
            seeds=5,
            publish=True,
            overlay_store=dst_ov,
        )
        assert demoted["templates"] == 0
        assert demoted["published"] == 0
        assert demoted["overlays"] == 0
        assert demoted["overlays_published"] == 0
        demoted_tpl = dst_store.get_template("live_tpl")
        assert demoted_tpl is not None
        assert demoted_tpl.status == "draft"
        demoted_ov = dst_ov.get_overlay("ov-live")
        assert demoted_ov is not None
        assert demoted_ov.status == "draft"
        dst_store.set_status("live_tpl", "live")
        dst_ov.set_status("ov-live", "live")

        # Updating a draft entry appends a new revision without publishing.
        upd_draft = import_release_bundle(
            dst_store,
            {
                "templates": [
                    {"spec": _spec("draft_tpl", title="Draft v2").model_dump(mode="json"), "status": "draft"}
                ],
                "overlays": [
                    {"spec": _overlay("ov-draft", title="Draft v2").model_dump(mode="json"), "status": "draft"}
                ],
            },
            publish=False,
            overlay_store=dst_ov,
        )
        assert upd_draft["templates"] == 1
        assert upd_draft["overlays"] == 1
        assert dst_store.get_template("draft_tpl").status == "draft"  # type: ignore[union-attr]
        assert dst_ov.get_overlay("ov-draft").status == "draft"  # type: ignore[union-attr]
        # Updating a live overlay with publish=False stages without advancing live_version.
        live_stage = import_release_bundle(
            dst_store,
            {"overlays": [{"spec": _overlay("ov-live", title="Live v3").model_dump(mode="json"), "status": "live"}]},
            publish=False,
            overlay_store=dst_ov,
        )
        assert live_stage["overlays"] == 1
        assert live_stage["overlays_staged"] == 1
        assert live_stage["overlays_published"] == 0
        # Re-importing live overlay with matching latest version and publish=True publishes without duplicating.
        live_pub = import_release_bundle(
            dst_store,
            {"overlays": [{"spec": _overlay("ov-live", title="Live v3").model_dump(mode="json"), "status": "live"}]},
            publish=True,
            overlay_store=dst_ov,
        )
        assert live_pub["overlays"] == 0
        assert live_pub["overlays_skipped"] == 1
        assert live_pub["overlays_published"] == 1
        ov_live_final = dst_ov.get_overlay("ov-live")
        assert ov_live_final is not None
        assert ov_live_final.live_version == 3
    finally:
        src_eng.dispose()
        dst_eng.dispose()


def test_export_import_preserves_trial_state(tmp_path: Path) -> None:
    src_eng = create_engine(f"sqlite:///{tmp_path / 'trial_src.sqlite'}")
    dst_eng = create_engine(f"sqlite:///{tmp_path / 'trial_dst.sqlite'}")
    meta = MetaData()
    src_tpl_t = templates_tables(meta)
    src_ov_t = overlay_tables(meta)
    meta.create_all(src_eng)
    meta.create_all(dst_eng)
    src_store = TemplateStore(src_eng, src_tpl_t)
    dst_store = TemplateStore(dst_eng, src_tpl_t)
    src_ov = OverlayStore(src_eng, src_ov_t)
    dst_ov = OverlayStore(dst_eng, src_ov_t)
    reg = GeneratorRegistry()
    reg.register(_ExpGen())
    t0 = datetime.datetime(2026, 12, 21, 10, 0, tzinfo=datetime.UTC)

    def _ov(ov_id: str, title: str) -> Any:
        return _overlay(ov_id, title=title)

    def _ctx() -> VerificationContext:
        assets = {
            w: EtchAsset(name=w, look="early", svg_sha256="x")
            for w in ("cow", "dog", "pig", "cat", "hen", "rat", "map:uk")
        }
        return VerificationContext(
            curriculum_skills=frozenset({"skill.vocab"}),
            input_sources=frozenset({"etch"}),
            etch_assets=assets,
            available_clips=frozenset(),
            snapshots={"curriculum_bundle": "c1", "etch_manifest": "e1"},
        )

    try:
        # Unpublished template & overlay in trial, plus live refinements with trial_version.
        tv1 = src_store.save_version(_spec("trial_only", title="Trial v1"), at=t0)
        src_store.start_trial("trial_only", tv1.version, meta={"stage": "calibration", "t1_pass": 1}, at=t0)
        lv1 = src_store.save_version(_spec("live_ref", title="Live v1"), at=t0)
        src_store.publish("live_ref", lv1.version, at=t0)
        lv2 = src_store.save_version(_spec("live_ref", title="Live v2 trial"), at=t0)
        src_store.start_trial("live_ref", lv2.version, meta={"stage": "ramp", "t2_seen": 2, "t2_right": 2}, at=t0)

        ov_t1 = src_ov.save_version(_ov("ov_trial", "Ov Trial"), at=t0)
        src_ov.start_trial("ov_trial", ov_t1.version, meta={"stage": "calibration"}, at=t0)
        ov_l1 = src_ov.save_version(_ov("ov_live_ref", "Ov Live v1"), at=t0)
        src_ov.publish("ov_live_ref", ov_l1.version, at=t0)
        ov_l2 = src_ov.save_version(_ov("ov_live_ref", "Ov Live v2 trial"), at=t0)
        src_ov.start_trial("ov_live_ref", ov_l2.version, meta={"stage": "ramp"}, at=t0)

        # Invalid trial fields fail pre-validation before any writes.
        with pytest.raises(ValueError, match="trial_version"):
            import_release_bundle(
                dst_store,
                {
                    "templates": [
                        {"spec": _spec("bad_t").model_dump(mode="json"), "status": "trial", "trial_version": 0}
                    ]
                },
                publish=False,
            )
        with pytest.raises(ValueError, match="trial_version"):
            import_release_bundle(
                dst_store,
                {
                    "templates": [
                        {"spec": _spec("bad_b").model_dump(mode="json"), "status": "trial", "trial_version": True}
                    ]
                },
                publish=False,
            )
        with pytest.raises(ValueError, match="trial_meta"):
            import_release_bundle(
                dst_store,
                {
                    "templates": [
                        {"spec": _spec("bad_m").model_dump(mode="json"), "status": "trial", "trial_meta": ["bad"]}
                    ]
                },
                publish=False,
            )

        bundle = export_release_bundle(
            src_store,
            release_id="rel-trial",
            created_at=t0,
            include_drafts=True,
            overlay_store=src_ov,
        )
        res = import_release_bundle(
            dst_store,
            bundle,
            registry=reg,
            context_factory=_ctx,
            seeds=5,
            publish=True,
            overlay_store=dst_ov,
        )
        assert res["failed"] == []
        assert res["overlays_failed"] == []

        # Unpublished trial entries are NEVER auto-published even when publish=True.
        t_only = dst_store.get_template("trial_only")
        assert t_only is not None
        assert (t_only.status, t_only.live_version, t_only.trial_version) == ("trial", None, 1)
        assert t_only.trial_meta is not None
        assert t_only.trial_meta["t1_pass"] == 1

        t_ref = dst_store.get_template("live_ref")
        assert t_ref is not None
        assert (t_ref.status, t_ref.live_version, t_ref.trial_version) == ("live", 1, 2)
        assert t_ref.trial_meta is not None
        assert t_ref.trial_meta["stage"] == "ramp"
        assert t_ref.trial_meta["prior_live_version"] is None

        o_only = dst_ov.get_overlay("ov_trial")
        assert o_only is not None
        assert (o_only.status, o_only.live_version, o_only.trial_version) == ("trial", None, 1)
        o_ref = dst_ov.get_overlay("ov_live_ref")
        assert o_ref is not None
        assert (o_ref.status, o_ref.live_version, o_ref.trial_version) == ("live", 1, 2)

        # Idempotent re-import leaves trial versions and advanced destination counters untouched.
        dst_store.update_trial_meta(
            "trial_only", {**(t_only.trial_meta or {}), "t1_pass": 2}, expected_version=1, at=t0
        )
        res2 = import_release_bundle(
            dst_store,
            bundle,
            registry=reg,
            context_factory=_ctx,
            seeds=5,
            publish=True,
            overlay_store=dst_ov,
        )
        assert res2["templates"] == 0
        assert res2["overlays"] == 0
        t_only_after = dst_store.get_template("trial_only")
        assert t_only_after is not None
        assert t_only_after.trial_meta is not None
        assert t_only_after.trial_meta["t1_pass"] == 2
        t_ref_after = dst_store.get_template("live_ref")
        assert t_ref_after is not None
        assert t_ref_after.trial_meta == t_ref.trial_meta
        o_ref_after = dst_ov.get_overlay("ov_live_ref")
        assert o_ref_after is not None
        assert o_ref_after.trial_meta == o_ref.trial_meta

        # Unresolved explicit trial_version fails pre-validation before any writes.
        with pytest.raises(ValueError, match="Unresolved template trial_version"):
            import_release_bundle(
                dst_store,
                {
                    "templates": [
                        {
                            "spec": _spec("unres_t").model_dump(mode="json"),
                            "version": 1,
                            "status": "trial",
                            "trial_version": 99,
                        }
                    ]
                },
                publish=False,
            )
        assert dst_store.get_template("unres_t") is None
        with pytest.raises(ValueError, match="Unresolved overlay trial_version"):
            import_release_bundle(
                dst_store,
                {
                    "overlays": [
                        {
                            "spec": _ov("unres_ov", "U").model_dump(mode="json"),
                            "version": 1,
                            "status": "trial",
                            "trial_version": 99,
                        }
                    ]
                },
                publish=False,
                overlay_store=dst_ov,
            )
        assert dst_ov.get_overlay("unres_ov") is None

        # Trial entry A@1 with newer draft B@2 replays without creating A@3 or moving trial_version.
        src_store.save_version(_spec("trial_only", title="Draft v2 newer"), at=t0)
        src_ov.save_version(_ov("ov_trial", "Ov Draft v2 newer"), at=t0)
        b_newer = export_release_bundle(
            src_store, release_id="rel-newer", created_at=t0, include_drafts=True, overlay_store=src_ov
        )
        import_release_bundle(
            dst_store, b_newer, registry=reg, context_factory=_ctx, seeds=5, publish=True, overlay_store=dst_ov
        )
        count_t = len(dst_store.list_versions("trial_only"))
        count_o = len(dst_ov.list_versions("ov_trial"))
        import_release_bundle(
            dst_store, b_newer, registry=reg, context_factory=_ctx, seeds=5, publish=True, overlay_store=dst_ov
        )
        assert len(dst_store.list_versions("trial_only")) == count_t
        assert len(dst_ov.list_versions("ov_trial")) == count_o
        t_chk = dst_store.get_template("trial_only")
        assert t_chk is not None
        assert t_chk.trial_version == 1

        # Distinct live and trial revisions sharing identical content hashes remain separate (and replay idempotently).
        eq_eng = create_engine(f"sqlite:///{tmp_path / 'eq_src.sqlite'}")
        eq_dst_eng = create_engine(f"sqlite:///{tmp_path / 'eq_dst.sqlite'}")
        meta2 = MetaData()
        eq_tt = templates_tables(meta2)
        eq_ot = overlay_tables(meta2)
        meta2.create_all(eq_eng)
        meta2.create_all(eq_dst_eng)
        try:
            es = TemplateStore(eq_eng, eq_tt)
            ed = TemplateStore(eq_dst_eng, eq_tt)
            eos = OverlayStore(eq_eng, eq_ot)
            eod = OverlayStore(eq_dst_eng, eq_ot)
            s_same = _spec("same_hash", title="Same")
            ev1 = es.save_version(s_same, at=t0)
            es.publish("same_hash", ev1.version, at=t0)
            ev2 = es.save_version(s_same, at=t0)
            es.start_trial("same_hash", ev2.version, meta={"stage": "calibration"}, at=t0)
            ov_same = _ov("ov_same", "Same Ov")
            o1 = eos.save_version(ov_same, at=t0)
            eos.publish("ov_same", o1.version, at=t0)
            o2 = eos.save_version(ov_same, at=t0)
            eos.start_trial("ov_same", o2.version, meta={"stage": "calibration"}, at=t0)
            eq_bundle = export_release_bundle(es, release_id="rel-eq", include_drafts=True, overlay_store=eos)
            import_release_bundle(
                ed, eq_bundle, registry=reg, context_factory=_ctx, seeds=5, publish=True, overlay_store=eod
            )
            got_eq = ed.get_template("same_hash")
            got_oeq = eod.get_overlay("ov_same")
            assert got_eq is not None
            assert (got_eq.live_version, got_eq.trial_version) == (1, 2)
            assert got_oeq is not None
            assert (got_oeq.live_version, got_oeq.trial_version) == (1, 2)
            import_release_bundle(
                ed, eq_bundle, registry=reg, context_factory=_ctx, seeds=5, publish=True, overlay_store=eod
            )
            assert len(ed.list_versions("same_hash")) == 2
            assert len(eod.list_versions("ov_same")) == 2

            # prior_live_version translates through destination version numbers (never raw source integer 1).
            rb_src = TemplateStore(eq_eng, eq_tt)
            a_spec = _spec("rb_map", title="A")
            b_spec = _spec("rb_map", title="B")
            c_spec = _spec("rb_map", title="C")
            x_spec = _spec("rb_map", title="X")
            ra1 = rb_src.save_version(a_spec, at=t0)
            rb_src.publish("rb_map", ra1.version, at=t0)
            rb2 = rb_src.save_version(b_spec, at=t0)
            rb_src.start_trial("rb_map", rb2.version, at=t0)
            rb_src.promote_trial("rb_map", at=t0)
            rc3 = rb_src.save_version(c_spec, at=t0)
            rb_src.start_trial("rb_map", rc3.version, at=t0)
            rb_bundle = export_release_bundle(rb_src, release_id="rel-rb-map", include_drafts=True)
            # Destination has unrelated X@1, A@2, B@3.
            ed.save_version(x_spec, at=t0)
            da2 = ed.save_version(a_spec, at=t0)
            db3 = ed.save_version(b_spec, at=t0)
            ed.publish("rb_map", db3.version, at=t0)
            import_release_bundle(ed, rb_bundle, registry=reg, context_factory=_ctx, seeds=5, publish=True)
            rb_dst = ed.get_template("rb_map")
            assert rb_dst is not None
            assert rb_dst.trial_meta is not None
            assert rb_dst.trial_meta["prior_live_version"] == da2.version
            rolled = ed.rollback_live("rb_map", at=t0)
            assert rolled.live_version == da2.version
        finally:
            eq_eng.dispose()
            eq_dst_eng.dispose()
    finally:
        src_eng.dispose()
        dst_eng.dispose()
