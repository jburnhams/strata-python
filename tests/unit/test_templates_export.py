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
from strata_python.templates.store import TemplateStore, templates_tables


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
