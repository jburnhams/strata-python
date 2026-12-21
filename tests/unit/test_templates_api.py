"""Unit tests for `strata_python.templates.api` (`TemplateService` and `make_templates_router`)."""

from __future__ import annotations

import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from sqlalchemy import MetaData, create_engine
from sqlalchemy.exc import IntegrityError

from strata_python.exercises import Verdict
from strata_python.templates import (
    BuiltOption,
    BuiltRound,
    EmptyModel,
    EtchAsset,
    GeneratorRegistry,
    PublishIn,
    RoundTemplate,
    SaveVersionIn,
    Step,
    TemplateCheckIn,
    TemplateConflictError,
    TemplateService,
    VerificationContext,
    Wording,
    make_templates_router,
    templates_from_specs,
    verification_summary,
)
from strata_python.templates.store import TemplateStore, templates_tables


class _ApiParams(EmptyModel):
    choices: int = Field(default=2, ge=2, le=4)


class _ApiGen:
    ref = "demo.api"
    version = 1
    ParamsModel: type[BaseModel] = _ApiParams
    DataModel: type[BaseModel] = EmptyModel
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
            prompt=f"Where is the {target}?",
            say=f"Where is the {target}?",
            options=tuple(
                BuiltOption(
                    id=f"opt_{w}",
                    label=w,
                    word=w,
                    picture=w,
                    correct=(w == target),
                    feedback="Yes!" if w == target else "No.",
                )
                for w in chosen
            ),
            answer=f"opt_{target}",
            key={"answer": f"opt_{target}"},
            target_word=target,
        )

    def check(self, key: Mapping[str, Any], response: Mapping[str, Any]) -> Verdict:
        ok = response.get("option_id") == key["answer"]
        return Verdict(correct=ok, score=1.0 if ok else 0.0, reason=None if ok else "wrong")


def _spec(template_id: str = "matching", *, requires_clips: bool = False) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "id": template_id,
        "role": "practice",
        "title": "Matching",
        "description": "Find the named picture",
        "icon": {"picture": "cow"},
        "area": "words",
        "curriculum": {"skills": [{"skill": "skill.vocab", "role": "primary"}]},
        "mechanics": {"stimulus": {"stage": "none"}, "interaction": "select_one", "scoring": "option_match"},
        "inputs": {"words": {"source": "procedural"}},
        "generator": {"ref": "demo.api", "version": 1, "params": {}},
        "wording": {"prompt": "Where is the {word}?"},
        "steps": [
            {"label": "2 choices", "scaffolding": "supported", "choices": 2},
            {"label": "3 choices", "scaffolding": "independent", "choices": 3},
        ],
        "scheduling": {"requires_audio_clips": requires_clips},
    }


def _env(tmp_path: Path) -> tuple[Any, TemplateStore, TemplateService, list[str]]:
    eng = create_engine(f"sqlite:///{tmp_path / 'api.sqlite'}")
    meta = MetaData()
    tables = templates_tables(meta)
    meta.create_all(eng)
    store = TemplateStore(eng, tables)
    reg = GeneratorRegistry()
    reg.register(_ApiGen())
    seen_modes: list[str] = []

    def ctx_factory(mode: str) -> VerificationContext:
        seen_modes.append(mode)
        assets = {
            w: EtchAsset(name=w, look="early", svg_sha256="abc") for w in ("cow", "dog", "pig", "cat", "hen", "rat")
        }
        return VerificationContext(
            curriculum_skills=frozenset({"skill.vocab"}),
            input_sources=frozenset({"procedural"}),
            etch_assets=assets,
            available_clips=frozenset() if mode == "publish" else None,
            snapshots={"curriculum_bundle": "c1", "etch_manifest": "e1"},
        )

    svc = TemplateService(store, reg, ctx_factory, input_sources=("procedural", "etch"))
    return eng, store, svc, seen_modes


def test_service_and_router_full_lifecycle(tmp_path: Path) -> None:
    eng, store, svc, seen_modes = _env(tmp_path)
    fb_spec = RoundTemplate.model_validate(_spec("fallback_tpl"))
    fb_catalog = templates_from_specs([fb_spec], snapshots={"fb": "1"})
    app = FastAPI()
    app.include_router(
        make_templates_router(
            lambda: svc,
            include_runtime_routes=True,
            runtime_fallback=lambda: fb_catalog,
            min_choices=2,
            max_choices=4,
            seed_limit=100,
            tries_factory=lambda: 3,
        )
    )
    try:
        with TestClient(app) as client:
            assert svc.live_ids() is None

            caps = client.get("/api/v1/templates/capabilities")
            assert caps.status_code == 200
            assert caps.json()["input_sources"] == ["etch", "procedural"]
            assert [g["ref"] for g in caps.json()["generators"]] == ["demo.api"]

            # Runtime fallback works before DB has rows and is blinded by default.
            fb_round = client.get("/api/v1/templates/fallback_tpl/round?seed=4")
            assert fb_round.status_code == 200
            fb_json = fb_round.json()
            assert fb_json["tries"] == 3
            assert "answer" not in fb_json
            assert "done_feedback" not in fb_json
            for opt in fb_json["options"]:
                assert not ({"correct", "feedback", "distractor", "reveal"} & opt.keys())
            fb_ans = svc.template_round("fallback_tpl", seed=4, fallback=fb_catalog).answer
            assert fb_ans is not None
            chk_ok = client.post(
                "/api/v1/templates/fallback_tpl/check",
                json={"seed": 4, "response": {"option_id": fb_ans}},
            )
            assert chk_ok.status_code == 200
            assert chk_ok.json() == {"correct": True, "score": 1.0, "reason": None}
            # Configured min/max choices and seed_limit apply equally to /round and /check (422).
            assert client.get("/api/v1/templates/fallback_tpl/round?choices=6&seed=1").status_code == 422
            assert client.get("/api/v1/templates/fallback_tpl/round?seed=100").status_code == 422
            assert (
                client.post(
                    "/api/v1/templates/fallback_tpl/check",
                    json={"choices": 6, "seed": 1, "response": {"option_id": "x"}},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/api/v1/templates/fallback_tpl/check",
                    json={"seed": 100, "response": {"option_id": "x"}},
                ).status_code
                == 422
            )
            assert client.get("/api/v1/templates/missing/round?seed=1").status_code == 404
            assert client.get("/api/v1/templates/fallback_tpl/round?level=0&choices=2&seed=1").status_code == 400
            assert (
                client.post(
                    "/api/v1/templates/missing/check", json={"seed": 1, "response": {"option_id": "x"}}
                ).status_code
                == 404
            )
            assert (
                client.post(
                    "/api/v1/templates/fallback_tpl/check",
                    json={"level": 0, "choices": 2, "seed": 1, "response": {"option_id": "x"}},
                ).status_code
                == 400
            )

            raw = _spec()
            verified = client.post("/api/v1/templates/verify", json={"spec": raw, "mode": "draft", "seeds": 5})
            assert verified.status_code == 200
            assert verified.json()["ok"] is True

            bad = {**raw, "wording": {"prompt": "Where is {nope}?"}}
            bad_save = client.post("/api/v1/templates/matching/versions", json={"spec": bad, "seeds": 5})
            assert bad_save.status_code == 400
            assert bad_save.json()["ok"] is False

            mismatch = client.post("/api/v1/templates/other/versions", json={"spec": raw, "seeds": 5})
            assert mismatch.status_code == 400

            saved = client.post(
                "/api/v1/templates/matching/versions",
                json={"spec": raw, "author": "strata-agent", "author_run_id": "run-1", "note": "v1", "seeds": 5},
            )
            assert saved.status_code == 201
            assert saved.json()["version"]["version"] == 1
            assert svc.live_ids() == []

            # Save v2 and check newest-first version listing.
            saved2 = client.post("/api/v1/templates/matching/versions", json={"spec": raw, "seeds": 5})
            assert saved2.status_code == 201
            versions = client.get("/api/v1/templates/matching/versions")
            assert versions.status_code == 200
            assert [v["version"] for v in versions.json()] == [2, 1]
            assert client.get("/api/v1/templates/nope/versions").status_code == 404

            assert len(client.get("/api/v1/templates?status=draft").json()) == 1
            assert client.get("/api/v1/templates/matching").status_code == 200
            assert client.get("/api/v1/templates/nope").status_code == 404

            assert client.post("/api/v1/templates/matching/versions/1/verify", json={"seeds": 5}).status_code == 200
            assert client.post("/api/v1/templates/matching/versions/99/verify", json={"seeds": 5}).status_code == 404
            assert (
                client.post("/api/v1/templates/matching/publish", json={"version": 99, "seeds": 5}).status_code == 404
            )

            # Zero seeds rejected on save/publish so sweep checks cannot be skipped.
            assert client.post("/api/v1/templates/matching/versions", json={"spec": raw, "seeds": 0}).status_code == 422
            assert client.post("/api/v1/templates/matching/publish", json={"version": 1, "seeds": 0}).status_code == 422

            # Retry IntegrityError up to 3 attempts, then raise TemplateConflictError -> HTTP 409.
            err = IntegrityError("insert", {}, Exception("dup"))
            with patch.object(store, "save_version", side_effect=err) as spy:
                conflict = client.post("/api/v1/templates/matching/versions", json={"spec": raw, "seeds": 5})
            assert conflict.status_code == 409
            assert spy.call_count == 3

            with patch.object(store, "save_version", side_effect=err), pytest.raises(TemplateConflictError):
                svc.save_version("matching", SaveVersionIn(spec=raw, seeds=5))

            # Publish-mode failure (missing clips) returns 400 with report.
            needs_clips = _spec("needs_clips", requires_clips=True)
            assert (
                client.post(
                    "/api/v1/templates/needs_clips/versions", json={"spec": needs_clips, "seeds": 5}
                ).status_code
                == 201
            )
            fail_pub = client.post("/api/v1/templates/needs_clips/publish", json={"version": 1, "seeds": 5})
            assert fail_pub.status_code == 400
            assert fail_pub.json()["ok"] is False

            # Successful publish promotes live_version and preserves publish context lookup.
            pub = client.post("/api/v1/templates/matching/publish", json={"version": 1, "note": "live", "seeds": 5})
            assert pub.status_code == 200
            assert pub.json()["template"]["status"] == "live"
            assert pub.json()["template"]["live_version"] == 1
            assert svc.live_ids() == ["matching"]
            assert "publish" in seen_modes
            assert client.get("/api/v1/templates/matching").json()["live"]["version"] == 1

            # Compact summary helper + direct check_response call.
            rep = svc.verify_spec(raw, mode="draft", seeds=5)
            summary = verification_summary(rep)
            assert summary["ok"] is True
            assert summary["errors"] == 0
            assert summary["issue_codes"] == []
            assert (
                svc.check_response("matching", TemplateCheckIn(seed=4, response={"option_id": "bad"})).correct is False
            )
            assert svc.publish_version("matching", PublishIn(version=99, seeds=5)) == (None, None)

            # Publishing a retired template maps ValueError to HTTP 400 (never 500).
            retired_spec = _spec("retired_tpl")
            assert (
                client.post(
                    "/api/v1/templates/retired_tpl/versions", json={"spec": retired_spec, "seeds": 5}
                ).status_code
                == 201
            )
            store.set_status("retired_tpl", "retired")
            retired_pub = client.post("/api/v1/templates/retired_tpl/publish", json={"version": 1, "seeds": 5})
            assert retired_pub.status_code == 400
            assert "retired" in retired_pub.json()["detail"]

        # Opt-in blind_rounds=False returns TemplateRoundOut with answer/feedback fields for trusted previews.
        preview_app = FastAPI()
        preview_app.include_router(
            make_templates_router(
                lambda: svc,
                include_runtime_routes=True,
                blind_rounds=False,
                runtime_fallback=lambda: fb_catalog,
            )
        )
        with TestClient(preview_app) as preview_client:
            unblind = preview_client.get("/api/v1/templates/fallback_tpl/round?seed=4")
            assert unblind.status_code == 200
            assert unblind.json()["answer"] is not None

        # Default router omits runtime /round and /check routes.
        plain_app = FastAPI()
        plain_app.include_router(make_templates_router(lambda: svc))
        with TestClient(plain_app) as plain_client:
            assert plain_client.get("/api/v1/templates/capabilities").status_code == 200
            assert plain_client.get("/api/v1/templates/matching/round?seed=1").status_code == 404

            # Trial start / promote / quarantine / rollback routes and TemplateDetail.trial.
            trial_raw = _spec("trial_tpl")
            assert (
                plain_client.post(
                    "/api/v1/templates/trial_tpl/versions", json={"spec": trial_raw, "seeds": 5}
                ).status_code
                == 201
            )
            assert (
                plain_client.post(
                    "/api/v1/templates/trial_tpl/versions", json={"spec": {**trial_raw, "title": "V2"}, "seeds": 5}
                ).status_code
                == 201
            )
            assert plain_client.post("/api/v1/templates/nope/trial", json={"version": 1}).status_code == 404
            assert plain_client.post("/api/v1/templates/trial_tpl/trial", json={"version": 99}).status_code == 404

            started = plain_client.post(
                "/api/v1/templates/trial_tpl/trial",
                json={"version": 1, "meta": {"queue_reason": "B0"}, "note": "t1"},
            )
            assert started.status_code == 200
            assert started.json()["status"] == "trial"
            assert started.json()["trial_version"] == 1
            detail = plain_client.get("/api/v1/templates/trial_tpl")
            assert detail.status_code == 200
            assert detail.json()["trial"]["version"] == 1
            assert detail.json()["trial_meta"]["queue_reason"] == "B0"

            quar = plain_client.post(
                "/api/v1/templates/trial_tpl/trial/quarantine",
                json={"reason": "mastered_misses", "note": "q"},
            )
            assert quar.status_code == 200
            assert quar.json()["status"] == "draft"
            assert quar.json()["trial_version"] is None
            assert plain_client.post("/api/v1/templates/trial_tpl/trial/promote").status_code == 400
            assert (
                plain_client.post("/api/v1/templates/trial_tpl/trial/quarantine", json={"reason": "x"}).status_code
                == 400
            )
            assert plain_client.post("/api/v1/templates/nope/trial/promote").status_code == 404
            assert plain_client.post("/api/v1/templates/nope/trial/quarantine", json={"reason": "x"}).status_code == 404
            assert plain_client.post("/api/v1/templates/nope/rollback").status_code == 404

            assert plain_client.post("/api/v1/templates/trial_tpl/trial", json={"version": 1}).status_code == 200
            started_detail = plain_client.get("/api/v1/templates/trial_tpl").json()
            run_id = started_detail["trial_meta"]["run_id"]
            assert isinstance(run_id, str)
            assert (
                plain_client.post(
                    "/api/v1/templates/trial_tpl/trial/promote",
                    json={"expected_version": 2, "seeds": 5},
                ).status_code
                == 400
            )
            assert (
                plain_client.post(
                    "/api/v1/templates/trial_tpl/trial/promote",
                    json={"expected_run_id": "stale-run", "seeds": 5},
                ).status_code
                == 400
            )
            prom1 = plain_client.post(
                "/api/v1/templates/trial_tpl/trial/promote",
                json={"note": "p1", "expected_version": 1, "expected_run_id": run_id, "seeds": 5},
            )
            assert prom1.status_code == 200
            assert prom1.json()["report"]["ok"] is True
            assert (
                prom1.json()["template"]["status"],
                prom1.json()["template"]["live_version"],
                prom1.json()["template"]["trial_version"],
            ) == ("live", 1, None)
            assert plain_client.post("/api/v1/templates/trial_tpl/rollback", json={"seeds": 5}).status_code == 400

            ref = plain_client.post("/api/v1/templates/trial_tpl/trial", json={"version": 2})
            assert ref.status_code == 200
            assert (ref.json()["status"], ref.json()["live_version"], ref.json()["trial_version"]) == ("live", 1, 2)
            assert plain_client.post("/api/v1/templates/trial_tpl/trial", json={"version": 1}).status_code == 400

            prom2 = plain_client.post("/api/v1/templates/trial_tpl/trial/promote", json={"seeds": 5})
            assert prom2.status_code == 200
            assert prom2.json()["template"]["live_version"] == 2
            assert (
                plain_client.post(
                    "/api/v1/templates/trial_tpl/rollback",
                    json={"expected_live_version": 99, "seeds": 5},
                ).status_code
                == 400
            )
            rb = plain_client.post(
                "/api/v1/templates/trial_tpl/rollback",
                json={"note": "undo", "expected_live_version": 2, "seeds": 5},
            )
            assert rb.status_code == 200
            assert rb.json()["report"]["ok"] is True
            assert rb.json()["template"]["live_version"] == 1

            # Publish-mode verification blocks promoting or explicitly rolling back to a version missing clips.
            assert plain_client.post("/api/v1/templates/needs_clips/trial", json={"version": 1}).status_code == 200
            fail_prom = plain_client.post("/api/v1/templates/needs_clips/trial/promote", json={"seeds": 5})
            assert fail_prom.status_code == 400
            assert fail_prom.json()["ok"] is False
            bad_v3 = plain_client.post(
                "/api/v1/templates/trial_tpl/versions",
                json={"spec": _spec("trial_tpl", requires_clips=True), "seeds": 5},
            )
            assert bad_v3.status_code == 201
            fail_rb = plain_client.post(
                "/api/v1/templates/trial_tpl/rollback",
                json={"version": 3, "seeds": 5},
            )
            assert fail_rb.status_code == 400
            assert fail_rb.json()["ok"] is False
            assert (
                plain_client.post("/api/v1/templates/trial_tpl/rollback", json={"version": 99, "seeds": 5}).status_code
                == 404
            )
    finally:
        eng.dispose()
