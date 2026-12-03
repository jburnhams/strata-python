"""Unit tests for strata_python.curriculum (bundle loader, DAG queries, and cross-subject pacing gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from strata_python.curriculum import (
    CurriculumBundle,
    InclusionRole,
    Relation,
    compute_content_hash,
    load_bundle,
    reached_band,
)


def _sample_raw() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bands": [
            {"id": "L0.1", "level": "L0", "order": 0, "title": "First steps"},
            {"id": "L0.2", "level": "L0", "order": 1, "title": "First words and counting"},
            {"id": "L1.1", "level": "L1", "order": 2, "title": "Early Core Foundations"},
        ],
        "subjects": [
            {"id": "maths", "title": "Mathematics", "inclusion_role": "statutory-core"},
            {"id": "english", "title": "English", "inclusion_role": "statutory-core"},
            {"id": "languages", "title": "Languages", "inclusion_role": "optional-track"},
        ],
        "strands": [
            {"id": "maths.number", "subject": "maths", "title": "Number"},
            {"id": "english.word_reading", "subject": "english", "title": "Word reading"},
            {"id": "languages.irish_l2", "subject": "languages", "title": "Irish L2"},
        ],
        "skills": [
            {
                "id": "maths.number.numerals.same",
                "title": "Match identical numerals",
                "strand": "maths.number",
                "subject": "maths",
                "level": "L0",
                "band": "L0.1",
                "inclusion_role": "prerequisite-bridge",
            },
            {
                "id": "maths.number.cardinality.count_objects",
                "title": "Count objects",
                "strand": "maths.number",
                "subject": "maths",
                "level": "L0",
                "band": "L0.2",
                "inclusion_role": "statutory-core",
            },
            {
                "id": "maths.number.subitising.perceptual",
                "title": "Perceptual subitising",
                "strand": "maths.number",
                "subject": "maths",
                "level": "L0",
                "band": "L0.2",
                "inclusion_role": "statutory-core",
            },
            {
                "id": "english.word_reading.letters_same",
                "title": "Match identical letters",
                "strand": "english.word_reading",
                "subject": "english",
                "level": "L0",
                "band": "L0.2",
                "inclusion_role": "prerequisite-bridge",
            },
            {
                "id": "english.word_reading.gpc_phase2",
                "title": "Phase 2 GPCs",
                "strand": "english.word_reading",
                "subject": "english",
                "level": "L0",
                "band": "L0.2",
                "inclusion_role": "statutory-core",
            },
            {
                "id": "languages.irish_l2.greetings",
                "title": "Irish greetings",
                "strand": "languages.irish_l2",
                "subject": "languages",
                "level": "L0",
                "band": "L0.2",
                "inclusion_role": "optional-track",
            },
            {
                "id": "maths.number.add_sub.add_within_20",
                "title": "Add within 20",
                "strand": "maths.number",
                "subject": "maths",
                "level": "L1",
                "band": "L1.1",
                "inclusion_role": "statutory-core",
            },
        ],
        "edges": [
            {
                "from": "maths.number.numerals.same",
                "to": "maths.number.cardinality.count_objects",
                "relation": "prerequisite-strong",
            },
            {
                "from": "maths.number.cardinality.count_objects",
                "to": "maths.number.add_sub.add_within_20",
                "relation": "prerequisite-strong",
            },
            {
                "from": "maths.number.subitising.perceptual",
                "to": "maths.number.cardinality.count_objects",
                "relation": "facilitates",
            },
        ],
        "misconceptions": [
            {
                "id": "maths.number.misconception.double_count",
                "title": "Counts an object twice",
                "skills": ["maths.number.cardinality.count_objects"],
            }
        ],
        "objectives": [
            {
                "id": "uk_eyfs.maths.number",
                "framework": "england-eyfs-2026",
                "stage": "EYFS",
                "area": "Mathematics",
                "text": "Have a deep understanding of number to 10.",
                "skills": ["maths.number.cardinality.count_objects"],
            }
        ],
    }
    return {
        "meta": {
            "schema_version": "1.0.0",
            "implementation": "flashtap",
            "source_commit": "fa7089f12345",
            "content_hash": compute_content_hash(payload),
        },
        **payload,
    }


def test_load_bundle_and_dag_queries(tmp_path: Path) -> None:
    raw = _sample_raw()
    p = tmp_path / "curriculum-bundle.json"
    p.write_text(json.dumps(raw), encoding="utf-8")

    bundle = load_bundle(p)
    assert len(bundle.bands) == 3
    assert len(bundle.skills) == 7
    assert bundle.prerequisites("maths.number.add_sub.add_within_20") == ("maths.number.cardinality.count_objects",)
    assert bundle.dependents("maths.number.numerals.same") == ("maths.number.cardinality.count_objects",)
    assert bundle.ancestors("maths.number.add_sub.add_within_20") == frozenset(
        {"maths.number.cardinality.count_objects", "maths.number.numerals.same"}
    )
    assert bundle.prerequisites("maths.number.cardinality.count_objects", relation=Relation.FACILITATES) == (
        "maths.number.subitising.perceptual",
    )
    assert bundle.stages_of("maths.number.cardinality.count_objects") == ("EYFS",)
    assert bundle.stages_of("maths.number.numerals.same") == ()


def test_load_bundle_rejects_tampered_hash(tmp_path: Path) -> None:
    raw = _sample_raw()
    raw["skills"][0]["title"] = "Tampered title"
    p = tmp_path / "curriculum-bundle.json"
    p.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="content_hash mismatch"):
        load_bundle(p)
    # Disabling hash check still parses structurally valid bundle
    b = load_bundle(p, verify_hash=False)
    assert b.skills_by_id["maths.number.numerals.same"].title == "Tampered title"


def test_bundle_rejects_band_monotonicity_violation() -> None:
    raw = _sample_raw()
    raw["edges"].append(
        {
            "from": "maths.number.add_sub.add_within_20",  # L1.1
            "to": "maths.number.subitising.perceptual",  # L0.2
            "relation": "prerequisite-strong",
        }
    )
    with pytest.raises(ValueError, match="Band monotonicity violation"):
        CurriculumBundle.model_validate(raw)


def test_bundle_rejects_prerequisite_cycle() -> None:
    raw = _sample_raw()
    raw["edges"].append(
        {
            "from": "maths.number.cardinality.count_objects",
            "to": "maths.number.subitising.perceptual",
            "relation": "prerequisite-strong",
        }
    )
    raw["edges"].append(
        {
            "from": "maths.number.subitising.perceptual",
            "to": "maths.number.cardinality.count_objects",
            "relation": "prerequisite-strong",
        }
    )
    with pytest.raises(ValueError, match="Cycle detected"):
        CurriculumBundle.model_validate(raw)


def test_active_skills_respects_optional_tracks() -> None:
    bundle = CurriculumBundle.model_validate(_sample_raw())
    default_ids = {s.id for s in bundle.active_skills()}
    assert "languages.irish_l2.greetings" not in default_ids

    with_irish = {s.id for s in bundle.active_skills(optional_tracks=["languages"])}
    assert "languages.irish_l2.greetings" in with_irish
    assert bundle.skills_by_id["languages.irish_l2.greetings"].inclusion_role == InclusionRole.OPTIONAL_TRACK


def test_pacing_gate_prevents_single_subject_runaway() -> None:
    bundle = CurriculumBundle.model_validate(_sample_raw())

    # Band 0 (L0.1) has 1 skill; showing it opens Band 1 (L0.2)
    assert reached_band(bundle, shown=lambda _: False) == 0
    assert reached_band(bundle, shown=lambda s: s == "maths.number.numerals.same") == 1

    # Band 1 (L0.2) has 2 core maths + 2 core english skills (plus 1 optional irish skill, excluded by default).
    # Showing ONLY the 2 maths skills (2/4 = 50%, english = 0/2) does NOT open Band 2 (L1.1).
    maths_only = {
        "maths.number.cardinality.count_objects",
        "maths.number.subitising.perceptual",
    }
    assert reached_band(bundle, shown=lambda s: s in maths_only, overall_share=0.5, subject_floor=0.5) == 0

    # Showing both maths + 1 english (3/4 >= 2/3 overall AND maths 2/2 >= 0.5, english 1/2 >= 0.5) opens Band 2!
    balanced = maths_only | {"english.word_reading.letters_same"}
    assert reached_band(bundle, shown=lambda s: s in balanced) == 2

    # Even if optional track `languages` is enrolled and Irish is NOT shown yet (3/5 = 60% < 2/3),
    # overall_share=2/3 holds Band 2 closed until 4/5 are shown.
    assert reached_band(bundle, shown=lambda s: s in balanced, optional_tracks=["languages"]) == 0
    assert (
        reached_band(
            bundle,
            shown=lambda s: s in (balanced | {"languages.irish_l2.greetings"}),
            optional_tracks=["languages"],
        )
        == 2
    )


def test_pacing_gate_opens_first_populated_band_when_earlier_bands_empty() -> None:
    bundle = CurriculumBundle.model_validate(_sample_raw())
    # App only implements skills in Band 1 (L0.2) and Band 2 (L1.1); Band 0 (L0.1) is empty.
    later_only = [
        "maths.number.cardinality.count_objects",
        "english.word_reading.letters_same",
        "maths.number.add_sub.add_within_20",
    ]
    # New learner with nothing shown gets Band 1 (first populated band), not locked at Band 0.
    assert reached_band(bundle, shown=lambda _: False, implemented_skills=later_only) == 1
    # Passing Band 1 opens Band 2.
    assert (
        reached_band(
            bundle,
            shown=lambda s: s in {"maths.number.cardinality.count_objects", "english.word_reading.letters_same"},
            implemented_skills=later_only,
        )
        == 2
    )
    # No implemented skills at all returns 0 safely.
    assert reached_band(bundle, shown=lambda _: False, implemented_skills=[]) == 0
