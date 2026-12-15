"""Lesson specs from a curriculum export, built on a tiny tree written to `tmp_path`."""

import json
from pathlib import Path

import pytest

from strata_python.lessonspec import build_spec, build_specs, eligible, limits_for, load_curriculum


def _write(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    skills = [
        {
            "id": "sci.a",
            "title": "A",
            "band": "L0.2",
            "knowledge_form": "conceptual",
            "description": "d",
            "provenance": [{"source": "prog", "ref": "Year 2, p. 10", "authority": "statute"}],
            "transfer_forms": ["t1"],
        },
        {
            "id": "sci.b",
            "title": "B",
            "band": "L1.2",
            "knowledge_form": "factual",
            "description": "d2",
            "provenance": [],
        },
        {
            "id": "sci.p",
            "title": "P",
            "band": "L0.1",
            "knowledge_form": "procedural",
            "description": "x",
            "provenance": [],
        },
    ]
    misc = [
        {
            "id": "misc.a",
            "title": "Wrong",
            "description": "believes x",
            "diagnostic_probe": "ask",
            "suggested_response": "say",
            "provenance": [{"source": "prog", "ref": "p. 3"}],
        }
    ]
    _write(tmp_path / "subjects/science/bio/nodes.json", {"skills": skills, "misconceptions": misc})
    _write(
        tmp_path / "subjects/science/bio/edges.json",
        {
            "edges": [
                {"from": "misc.a", "to": "sci.a", "relation": "misconception-of"},
                {"from": "sci.p", "to": "sci.a", "relation": "prerequisite-strong"},
            ]
        },
    )
    _write(
        tmp_path / "subjects/maths/num/nodes.json",
        {"skills": [{"id": "m.1", "title": "M", "band": "L0.1", "knowledge_form": "conceptual", "description": ""}]},
    )
    _write(
        tmp_path / "mappings/fw.json",
        {
            "source": "fw",
            "objectives": [
                {"code": "o1", "text": "Compare living things.", "nodes": ["sci.a"]},
                {"code": "o2", "text": "Same ref as provenance.", "nodes": ["sci.a"]},
                {"code": "o3", "text": "", "nodes": ["sci.a"]},
            ],
        },
    )
    return tmp_path


def test_a_spec_gathers_passages_misconceptions_and_limits(root: Path) -> None:
    spec = build_spec(load_curriculum(root), "sci.a")
    assert spec.band == "L0.2"
    assert spec.limits.max_sentences == 3
    assert spec.transfer_forms == ("t1",)
    assert [(p.source, p.ref, bool(p.text)) for p in spec.passages] == [
        ("prog", "Year 2, p. 10", False),
        ("fw", "o1", True),
        ("fw", "o2", True),
    ]
    assert [m.id for m in spec.misconceptions] == ["misc.a"]
    assert spec.misconceptions[0].probe == "ask"
    assert spec.to_dict()["skill"] == "sci.a"


def test_only_factual_or_conceptual_skills_are_eligible(root: Path) -> None:
    g = load_curriculum(root)
    assert not eligible(g.skills["sci.p"])
    with pytest.raises(ValueError, match="cannot teach"):
        build_spec(g, "sci.p")
    with pytest.raises(ValueError, match="unknown skill"):
        build_spec(g, "nope")


def test_specs_are_ordered_by_band_and_can_be_limited_to_a_subject(root: Path) -> None:
    g = load_curriculum(root)
    assert [s.skill for s in build_specs(g)] == ["m.1", "sci.a", "sci.b"]
    assert [s.skill for s in build_specs(g, subjects=("science",))] == ["sci.a", "sci.b"]


def test_limits_grow_with_the_band_and_odd_bands_get_the_widest() -> None:
    assert limits_for("L0.3").max_words == 20
    assert limits_for("L0.4").max_sentences == 6
    assert limits_for("L1.1").max_words == 60
    assert limits_for("L2").max_sentences == 8
    assert limits_for("early") == limits_for("L9.9")


def test_a_bad_file_is_named(tmp_path: Path) -> None:
    _write(tmp_path / "subjects/x/y/nodes.json", [])
    with pytest.raises(ValueError, match="expected a JSON object"):
        load_curriculum(tmp_path)
