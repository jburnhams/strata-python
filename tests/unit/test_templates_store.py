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
)
from strata_python.templates.store import TemplateStore, templates_tables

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
