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
                {"code": "o2", "text": "A second objective.", "nodes": ["sci.a"]},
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


def test_an_objective_that_is_the_provenance_row_gives_it_its_words(root: Path) -> None:
    _write(
        root / "mappings/prog.json",
        {
            "source": "prog",
            "objectives": [{"code": "Year 2, p. 10", "text": "The programme's words.", "nodes": ["sci.a"]}],
        },
    )
    spec = build_spec(load_curriculum(root), "sci.a")
    first = spec.passages[0]
    assert (first.source, first.ref, first.text) == ("prog", "Year 2, p. 10", "The programme's words.")
    assert len(spec.passages) == 3


def test_a_mapping_with_no_source_is_named_by_its_file(root: Path) -> None:
    _write(root / "mappings/stem-only.json", {"objectives": [{"code": "x", "text": "T.", "nodes": ["sci.a"]}]})
    sources = {p.source for p in build_spec(load_curriculum(root), "sci.a").passages}
    assert "stem-only" in sources


def test_secondary_skills_follow_the_lesson_rule(root: Path) -> None:
    g = load_curriculum(root)
    assert build_spec(g, "sci.a", also=["sci.b"]).also == ("sci.b",)
    for bad in (["sci.a"], ["sci.b", "sci.b"], ["x", "y", "z"]):
        with pytest.raises(ValueError, match="also must name"):
            build_spec(g, "sci.a", also=bad)


def test_an_edge_to_a_missing_misconception_is_refused(root: Path) -> None:
    g = load_curriculum(root)
    g.misconception_of["sci.a"].append("misc.gone")
    with pytest.raises(ValueError, match=r"misc\.gone"):
        build_spec(g, "sci.a")


def test_nulls_are_empty_text_never_the_word_none(root: Path) -> None:
    g = load_curriculum(root)
    g.skills["sci.a"] = {
        **g.skills["sci.a"],
        "provenance": [{"source": "prog", "ref": None, "authority": None}],
        "transfer_forms": None,
    }
    g.misconceptions["misc.a"] = {"id": "misc.a", "title": None, "diagnostic_probe": None}
    spec = build_spec(g, "sci.a")
    assert (spec.passages[0].ref, spec.passages[0].authority) == ("", "")
    assert spec.transfer_forms == ()
    assert (spec.misconceptions[0].title, spec.misconceptions[0].probe) == ("", "")


def test_a_missing_root_and_malformed_rows_fail_loudly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not a curriculum export"):
        load_curriculum(tmp_path / "typo")
    _write(tmp_path / "subjects/s/t/nodes.json", {"skills": [{"title": "no id"}]})
    with pytest.raises(ValueError, match=r"nodes\.json: a row has no 'id'"):
        load_curriculum(tmp_path)
    _write(tmp_path / "subjects/s/t/nodes.json", {"skills": "nope"})
    with pytest.raises(ValueError, match="'skills' must be a list of objects"):
        load_curriculum(tmp_path)
    _write(tmp_path / "subjects/s/t/nodes.json", {"skills": []})
    _write(tmp_path / "mappings/m.json", {"objectives": [{"code": "c", "nodes": "x"}]})
    with pytest.raises(ValueError, match="'nodes' of an objective"):
        load_curriculum(tmp_path)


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


def test_a_provenance_row_with_no_source_names_its_skill(root: Path) -> None:
    g = load_curriculum(root)
    g.skills["sci.a"] = {**g.skills["sci.a"], "provenance": [{"ref": "p. 1"}]}
    with pytest.raises(ValueError, match=r"sci\.a: a provenance row has no 'source'"):
        build_spec(g, "sci.a")


def test_an_objective_mapped_twice_is_one_passage(root: Path) -> None:
    _write(
        root / "mappings/dup.json",
        {"source": "fw", "objectives": [{"code": "o1", "text": "Compare living things.", "nodes": ["sci.a", "sci.a"]}]},
    )
    texts = [p.text for p in build_spec(load_curriculum(root), "sci.a").passages if p.text == "Compare living things."]
    assert len(texts) == 1
