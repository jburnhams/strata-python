"""Versioned `TemplateStore` and `input_snapshots` on real SQLite files and a real throwaway Postgres."""

from __future__ import annotations

import datetime
import os
from collections.abc import Iterator

import pytest
from sqlalchemy import MetaData

import strata_python.db as db
from strata_python.db import guard, testserver
from strata_python.db.scratch import scratch_database
from strata_python.db.testing import scratch_engine
from strata_python.templates import (
    CurriculumSpec,
    GeneratorSpec,
    IconRef,
    InputBinding,
    MechanicsSpec,
    RoundTemplate,
    SkillLink,
    Step,
    StimulusSpec,
    Wording,
    initial_trial_meta,
)
from strata_python.templates.store import OverlayStore, TemplateStore, overlay_tables, templates_tables

PG = (
    os.environ.get("STRATA_TEST_PG") == "1"
    or (os.name != "nt" and os.geteuid() != 0 and testserver.available())
    or bool(os.environ.get(guard.TEST_ADMIN_URL))
)
BACKENDS = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(not PG, reason="no throwaway Postgres"))]


@pytest.fixture(params=BACKENDS)
def store(request: pytest.FixtureRequest) -> Iterator[TemplateStore]:
    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    tables = templates_tables(meta)
    with scratch_database(request.param == "postgres") as url:
        engine = scratch_engine(url)
        meta.create_all(engine)
        try:
            yield TemplateStore(engine, tables)
        finally:
            engine.dispose()


def _tpl(tpl_id: str = "matching", title: str = "Matching") -> RoundTemplate:
    return RoundTemplate(
        id=tpl_id,
        role="practice",
        title=title,
        description="Find the picture.",
        icon=IconRef(picture="cow"),
        area="words",
        curriculum=CurriculumSpec(skills=(SkillLink(skill="english.vocab", role="primary"),)),
        mechanics=MechanicsSpec(stimulus=StimulusSpec(), interaction="select_one", scoring="option_match"),
        inputs={"words": InputBinding(source="taxonomy:learning/picture-words")},
        generator=GeneratorSpec(ref="flashtap.pool_pick", version=1),
        wording=Wording(prompt="Where is the {word}?"),
        steps=(Step(label="Two choices", scaffolding="supported", choices=2),),
    )


def test_the_same_run_sending_the_same_spec_again_adds_no_version(store: TemplateStore) -> None:
    first = store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1")
    again = store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1", note="retried")
    assert again.version == first.version == 1
    assert store.save_version(_tpl(title="V2"), author="strata-agent", author_run_id="run-1").version == 2
    assert store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-2").version == 3
    assert store.save_version(_tpl(title="V1"), author="human").version == 4
    assert [v.version for v in store.list_versions("matching")] == [1, 2, 3, 4]
    # run-1 goes back to V1 after its V2: a new revision, not the old one
    assert store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1").version == 5
    store.set_status("matching", "retired")
    with pytest.raises(ValueError, match="retired"):
        store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1")


def test_a_late_retry_does_not_undo_a_save_made_since(store: TemplateStore) -> None:
    store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1")
    store.save_version(_tpl(title="Edited"), author="human")
    # the run's first send landed but its reply was lost: sending it again must not put V1 back over the edit
    assert store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1").version == 1
    assert [v.version for v in store.list_versions("matching")] == [1, 2]


def test_versions_publish_status_and_retired_guard(store: TemplateStore) -> None:
    t0 = datetime.datetime(2026, 12, 21, 6, 0, tzinfo=datetime.UTC)
    v1 = store.save_version(_tpl(title="V1"), author="strata-agent", author_run_id="run-1", at=t0)
    v2 = store.save_version(_tpl(title="V2"), author="human", note="tweaked", at=t0 + datetime.timedelta(minutes=5))
    assert (v1.version, v2.version) == (1, 2)
    assert v1.content_hash != v2.content_hash
    assert v1.author_run_id == "run-1"

    tpl = store.get_template("matching")
    assert tpl is not None
    assert (tpl.status, tpl.live_version, tpl.latest_version, tpl.note) == ("draft", None, 2, "tweaked")
    assert store.get_template("missing") is None
    assert store.get_version("matching", 99) is None
    assert [v.version for v in store.list_versions("matching")] == [1, 2]
    assert [t.id for t in store.list_templates(status="draft")] == ["matching"]

    with pytest.raises(ValueError, match="no live_version"):
        store.set_status("matching", "live")
    with pytest.raises(ValueError, match="Template status must be one of"):
        store.set_status("matching", "bad")  # type: ignore[arg-type]
    with pytest.raises(KeyError, match="Unknown template"):
        store.set_status("nope", "reviewed")
    with pytest.raises(KeyError, match="Unknown template"):
        store.publish("nope", 1)
    with pytest.raises(KeyError, match="has no version 99"):
        store.publish("matching", 99)

    reviewed = store.set_status("matching", "reviewed", note="looks good")
    assert reviewed.status == "reviewed"
    live = store.publish("matching", 2, review_summary={"ok": True}, note="shipped")
    assert (live.status, live.live_version, live.note) == ("live", 2, "shipped")
    got_v2 = store.get_version("matching", 2)
    assert got_v2 is not None
    assert got_v2.review_summary == {"ok": True}

    retired = store.set_status("matching", "retired")
    assert retired.status == "retired"
    with pytest.raises(ValueError, match="retired"):
        store.save_version(_tpl(title="V3"))
    with pytest.raises(ValueError, match="retired"):
        store.publish("matching", 2)
    with pytest.raises(ValueError, match="retired"):
        store.set_status("matching", "draft")


def test_snapshots_and_release_export(store: TemplateStore) -> None:
    t0 = datetime.datetime(2026, 12, 21, 6, 0, tzinfo=datetime.UTC)
    s1 = store.save_snapshot("curriculum_bundle", "h1", {"count": 10}, {"skills": ["a"]}, at=t0)
    assert store.save_snapshot("curriculum_bundle", "h1", {"count": 99}, {"skills": ["b"]}, at=t0) == s1
    s2 = store.save_snapshot(
        "curriculum_bundle", "h2", {"count": 11}, {"skills": ["a", "b"]}, at=t0 + datetime.timedelta(minutes=1)
    )
    assert store.get_snapshot("curriculum_bundle", "h1") == s1
    assert store.get_snapshot("curriculum_bundle", "missing") is None
    assert store.latest_snapshot("curriculum_bundle") == s2
    assert store.latest_snapshot("missing") is None

    v1 = store.save_version(_tpl("matching", title="Live match"), at=t0)
    store.save_version(_tpl("draft_only", title="Draft"), at=t0)
    store.publish("matching", v1.version, at=t0)

    release = store.export_release("rel-1", app_version="0.124.0", created_at=t0)
    assert release["release_id"] == "rel-1"
    assert release["app_version"] == "0.124.0"
    assert [t["template_id"] for t in release["templates"]] == ["matching"]
    assert release["templates"][0]["content_hash"] == v1.content_hash
    assert "status" not in release["templates"][0]
    assert release["input_snapshots"]["curriculum_bundle"]["version_hash"] == "h2"

    # include_drafts=True exports live, reviewed, and draft templates (excluding retired) plus draft_versions.
    v2_draft = store.save_version(_tpl("matching", title="Draft v2"), at=t0)
    vr = store.save_version(_tpl("reviewed_only", title="Reviewed"), at=t0)
    store.set_status("reviewed_only", "reviewed", at=t0)
    store.save_version(_tpl("retired_only", title="Retired"), at=t0)
    store.set_status("retired_only", "retired", at=t0)

    full = store.export_release("rel-full", app_version="0.124.0", created_at=t0, include_drafts=True)
    by_id = {t["template_id"]: t for t in full["templates"]}
    assert sorted(by_id) == ["draft_only", "matching", "reviewed_only"]
    assert by_id["matching"]["status"] == "live"
    assert by_id["matching"]["live_version"] == v1.version
    assert by_id["matching"]["content_hash"] == v1.content_hash
    assert [d["version"] for d in by_id["matching"]["draft_versions"]] == [v2_draft.version]
    assert by_id["draft_only"]["status"] == "draft"
    assert by_id["draft_only"]["live_version"] is None
    assert by_id["reviewed_only"]["status"] == "reviewed"
    assert by_id["reviewed_only"]["version"] == vr.version
    assert by_id["reviewed_only"]["live_version"] is None


def test_trial_lifecycle_and_rollback(store: TemplateStore) -> None:
    t0 = datetime.datetime(2026, 12, 21, 7, 0, tzinfo=datetime.UTC)
    v1 = store.save_version(_tpl("alpha", title="V1"), at=t0)
    v2 = store.save_version(_tpl("alpha", title="V2"), at=t0 + datetime.timedelta(minutes=1))
    v3 = store.save_version(_tpl("alpha", title="V3"), at=t0 + datetime.timedelta(minutes=2))

    with pytest.raises(KeyError, match="Unknown template"):
        store.start_trial("missing", 1, at=t0)
    with pytest.raises(KeyError, match="has no version 99"):
        store.start_trial("alpha", 99, at=t0)
    with pytest.raises(ValueError, match="no trial_version"):
        store.set_status("alpha", "trial", at=t0)
    with pytest.raises(ValueError, match="no active trial_version"):
        store.promote_trial("alpha", at=t0)
    with pytest.raises(ValueError, match="no active trial to quarantine"):
        store.quarantine_trial("alpha", reason="oops", at=t0)
    with pytest.raises(ValueError, match="no live_version"):
        store.rollback_live("alpha", at=t0)
    with pytest.raises(ValueError, match="no active trial_version"):
        store.update_trial_meta("alpha", {"stage": "ramp"}, at=t0)

    # Unpublished template enters status="trial" and quarantines back to "draft".
    tri = store.start_trial("alpha", v1.version, meta={"queue_reason": "B0"}, at=t0)
    assert (tri.status, tri.live_version, tri.trial_version) == ("trial", None, 1)
    assert tri.trial_meta is not None
    assert tri.trial_meta["stage"] == "calibration"
    assert tri.trial_meta["prior_live_version"] is None

    upd = store.update_trial_meta("alpha", {**tri.trial_meta, "t1_pass": 3}, expected_version=1, at=t0)
    assert upd.trial_meta is not None
    assert upd.trial_meta["t1_pass"] == 3
    with pytest.raises(ValueError, match="expected 2"):
        store.update_trial_meta("alpha", {}, expected_version=2, at=t0)

    quar = store.quarantine_trial("alpha", reason="mastered_misses", note="needs fix", at=t0)
    assert (quar.status, quar.live_version, quar.trial_version, quar.note) == ("draft", None, None, "needs fix")
    assert quar.trial_meta is not None
    assert quar.trial_meta["quarantine_reason"] == "mastered_misses"

    # Re-enter trial and promote unpublished -> live (prior_live_version is None).
    store.start_trial("alpha", v1.version, at=t0)
    promoted = store.promote_trial("alpha", review_summary={"ok": True}, note="auto", at=t0)
    assert (promoted.status, promoted.live_version, promoted.trial_version) == ("live", 1, None)
    assert promoted.trial_meta is not None
    assert promoted.trial_meta["prior_live_version"] is None
    got_v1 = store.get_version("alpha", 1)
    assert got_v1 is not None
    assert got_v1.review_summary == {"ok": True}

    with pytest.raises(ValueError, match="no recorded prior_live_version"):
        store.rollback_live("alpha", at=t0)

    # Live refinement keeps status="live" and live_version=1 while trialling v2; prior_live_version stays None until promote.
    with pytest.raises(ValueError, match="already live"):
        store.start_trial("alpha", v1.version, at=t0)
    ref = store.start_trial("alpha", v2.version, meta={"queue_reason": "live_ref"}, at=t0)
    assert (ref.status, ref.live_version, ref.trial_version) == ("live", 1, 2)
    assert ref.trial_meta is not None
    assert ref.trial_meta["prior_live_version"] is None

    # Quarantining a live refinement keeps live_version serving uninterrupted.
    qref = store.quarantine_trial("alpha", reason="answer_leak", at=t0)
    assert (qref.status, qref.live_version, qref.trial_version) == ("live", 1, None)

    # Export with include_drafts=True preserves trial_version, trial_meta, and older trial_version specs.
    store.start_trial("alpha", v2.version, meta={"stage": "ramp"}, at=t0)
    live_only = store.export_release("rel-live", created_at=t0)
    assert "trial_version" not in live_only["templates"][0]
    full = store.export_release("rel-full", created_at=t0, include_drafts=True)
    entry = full["templates"][0]
    assert entry["status"] == "live"
    assert entry["live_version"] == 1
    assert entry["trial_version"] == 2
    assert entry["trial_meta"]["stage"] == "ramp"
    assert [d["version"] for d in entry["draft_versions"]] == [2, 3]

    # Promote v2 -> live, then verify start_trial with initial_trial_meta() preserves prior_live_version=1.
    prom2 = store.promote_trial("alpha", at=t0)
    assert (prom2.status, prom2.live_version, prom2.trial_version) == ("live", 2, None)
    assert prom2.trial_meta is not None
    assert prom2.trial_meta["prior_live_version"] == 1

    # Export with live=2, trial=3, prior_live_version=1 includes v1 rollback revision without duplicates.
    t_v3 = store.start_trial("alpha", v3.version, meta=initial_trial_meta(started_at=t0), at=t0)
    assert t_v3.trial_meta is not None
    assert t_v3.trial_meta["prior_live_version"] == 1
    run3 = t_v3.trial_meta["run_id"]
    with pytest.raises(ValueError, match="trial_version is 3"):
        store.promote_trial("alpha", expected_version=2, at=t0)
    with pytest.raises(ValueError, match="run_id"):
        store.promote_trial("alpha", expected_run_id="wrong-run", at=t0)
    with pytest.raises(ValueError, match="trial_version is 3"):
        store.quarantine_trial("alpha", reason="x", expected_version=2, at=t0)
    with pytest.raises(ValueError, match="run_id"):
        store.quarantine_trial("alpha", reason="x", expected_run_id="wrong-run", at=t0)
    exp_rb = {
        t["template_id"]: t for t in store.export_release("rel-rb", created_at=t0, include_drafts=True)["templates"]
    }
    assert [d["version"] for d in exp_rb["alpha"]["draft_versions"]] == [1, 3]
    store.quarantine_trial("alpha", reason="reset", expected_version=3, expected_run_id=run3, at=t0)

    # Explicit rollback to v1 (clearing matching trial_version), then back via prior_live_version.
    store.start_trial("alpha", v1.version, at=t0)
    with pytest.raises(ValueError, match="live_version is 2"):
        store.rollback_live("alpha", version=1, expected_live_version=99, at=t0)
    rb_explicit = store.rollback_live("alpha", version=1, expected_live_version=2, note="revert", at=t0)
    assert (rb_explicit.status, rb_explicit.live_version, rb_explicit.trial_version) == ("live", 1, None)
    assert rb_explicit.trial_meta is not None
    assert rb_explicit.trial_meta["prior_live_version"] == 2

    rb_prior = store.rollback_live("alpha", at=t0)
    assert rb_prior.live_version == 2
    assert rb_prior.trial_meta is not None
    assert rb_prior.trial_meta["rolled_back_to"] == 2

    # Publishing a different version on an unpublished trial preserves its trial_version and evidence.
    store.save_version(_tpl("beta", title="B1"), at=t0)
    store.save_version(_tpl("beta", title="B2"), at=t0)
    tb = store.start_trial("beta", 1, meta={"t1_pass": 2}, at=t0)
    assert tb.trial_meta is not None
    first_run = tb.trial_meta["run_id"]
    full_beta = {
        t["template_id"]: t for t in store.export_release("rel-b", created_at=t0, include_drafts=True)["templates"]
    }
    assert full_beta["beta"]["status"] == "trial"
    assert full_beta["beta"]["version"] == 1
    assert full_beta["beta"]["trial_version"] == 1
    assert [d["version"] for d in full_beta["beta"]["draft_versions"]] == [2]
    pub_other = store.publish("beta", 2, at=t0)
    assert (pub_other.status, pub_other.live_version, pub_other.trial_version) == ("live", 2, 1)
    assert pub_other.trial_meta is not None
    assert pub_other.trial_meta["t1_pass"] == 2
    store.quarantine_trial("beta", reason="restart", at=t0)
    tb_restart = store.start_trial("beta", 1, at=t0)
    assert tb_restart.trial_meta is not None
    assert tb_restart.trial_meta["run_id"] != first_run

    # Export when live_version > trial_version preserves the older trial_version inside draft_versions.
    store.publish("alpha", v3.version, at=t0)
    store.start_trial("alpha", v1.version, at=t0)
    full_alpha = {
        t["template_id"]: t for t in store.export_release("rel-a", created_at=t0, include_drafts=True)["templates"]
    }
    assert full_alpha["alpha"]["live_version"] == 3
    assert full_alpha["alpha"]["trial_version"] == 1
    assert [d["version"] for d in full_alpha["alpha"]["draft_versions"]] == [1, 2]

    # Publishing the active trial version clears trial_version while updating prior_live_version to the outgoing live (3).
    pub_trial = store.publish("alpha", v1.version, at=t0)
    assert (pub_trial.live_version, pub_trial.trial_version) == (1, None)
    assert pub_trial.trial_meta is not None
    assert pub_trial.trial_meta["prior_live_version"] == 3
    # update_trial_meta preserves store-owned prior_live_version, run_id, and started_at on live refinements.
    live_ref = store.start_trial("alpha", v2.version, at=t0)
    assert live_ref.trial_meta is not None
    ref_run_id = live_ref.trial_meta["run_id"]
    ref_upd = store.update_trial_meta("alpha", {"stage": "ramp", "t2_seen": 1}, expected_version=2, at=t0)
    assert ref_upd.trial_meta is not None
    assert ref_upd.trial_meta["prior_live_version"] == 3
    assert ref_upd.trial_meta["run_id"] == ref_run_id
    assert ref_upd.trial_meta["started_at"] == t0.isoformat()
    assert ref_upd.trial_meta["t2_seen"] == 1
    assert store.set_status("beta", "draft").trial_version is None
    assert store.publish("beta", 1).live_version == 1

    # Retired terminal guard on all trial/rollback methods.
    store.set_status("alpha", "retired")
    with pytest.raises(ValueError, match="retired"):
        store.start_trial("alpha", v2.version)
    with pytest.raises(ValueError, match="retired"):
        store.update_trial_meta("alpha", {})
    with pytest.raises(ValueError, match="retired"):
        store.promote_trial("alpha")
    with pytest.raises(ValueError, match="retired"):
        store.quarantine_trial("alpha", reason="x")
    with pytest.raises(ValueError, match="retired"):
        store.rollback_live("alpha", version=1)

    with pytest.raises(KeyError, match="Unknown template"):
        store.promote_trial("nope")
    with pytest.raises(KeyError, match="Unknown template"):
        store.quarantine_trial("nope", reason="x")
    with pytest.raises(KeyError, match="Unknown template"):
        store.rollback_live("nope")
    with pytest.raises(KeyError, match="Unknown template"):
        store.update_trial_meta("nope", {})
    assert store.publish("beta", 1).live_version == 1
    with pytest.raises(KeyError, match="has no version 99"):
        store.rollback_live("beta", version=99)


def test_overlay_trial_lifecycle(store: TemplateStore) -> None:
    from strata_python.templates.overlay import TemplateOverlay

    meta = MetaData(naming_convention=db.NAMING_CONVENTION)
    ov_tables = overlay_tables(meta)
    meta.create_all(store.engine)
    ov_store = OverlayStore(store.engine, ov_tables)
    t0 = datetime.datetime(2026, 12, 21, 8, 0, tzinfo=datetime.UTC)

    def _ov(skill: str) -> TemplateOverlay:
        return TemplateOverlay.model_validate(
            {
                "schema_version": 1,
                "id": "story_one",
                "overlay_kind": "story",
                "title": "Story One",
                "level": "L0.2",
                "skills": [{"skill": skill, "role": "primary"}],
                "content": {"sentences": [{"text": "The cat sat."}]},
            }
        )

    v1 = ov_store.save_version(_ov("skill.one"), at=t0)
    v2 = ov_store.save_version(_ov("skill.two"), at=t0)
    assert ov_store.start_trial("story_one", v1.version, at=t0).status == "trial"
    ov_store.update_trial_meta("story_one", {"stage": "ramp"}, expected_version=1, at=t0)
    prom1 = ov_store.promote_trial("story_one", review_summary={"ok": True}, at=t0)
    assert (prom1.status, prom1.live_version, prom1.trial_version, prom1.primary_skill) == (
        "live",
        1,
        None,
        "skill.one",
    )

    ref = ov_store.start_trial("story_one", v2.version, at=t0)
    assert (ref.status, ref.live_version, ref.trial_version, ref.primary_skill) == ("live", 1, 2, "skill.one")
    ov_store.quarantine_trial("story_one", reason="bad", at=t0)
    assert ov_store.get_overlay("story_one") is not None
    assert ov_store.start_trial("story_one", v2.version, at=t0).trial_version == 2
    prom2 = ov_store.promote_trial("story_one", at=t0)
    assert (prom2.live_version, prom2.primary_skill) == (2, "skill.two")

    # Export with live_version > trial_version includes older trial spec in draft_versions.
    ov_store.start_trial("story_one", v1.version, at=t0)
    exported = ov_store.export_overlays(include_drafts=True)
    assert exported[0]["trial_version"] == 1
    assert [d["version"] for d in exported[0]["draft_versions"]] == [1]

    rb = ov_store.rollback_live("story_one", at=t0)
    assert (rb.live_version, rb.primary_skill, rb.trial_version) == (1, "skill.one", None)

    ov_store.start_trial("story_one", v2.version, at=t0)
    ov_store.set_status("story_one", "retired", at=t0)
    retired = ov_store.get_overlay("story_one")
    assert retired is not None
    assert retired.trial_version is None
    with pytest.raises(ValueError, match="retired"):
        ov_store.start_trial("story_one", v1.version)
