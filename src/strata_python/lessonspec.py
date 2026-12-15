"""Lesson specs read from a curriculum export: what an author agent and a judge are given for one skill.

A spec says what a lesson for a skill must teach and what it may be checked against, never the lesson's wording. It is
built from the skill graph alone (a skill node, the objectives mapped to it, the misconceptions that point at it), so
many lessons can be started without a person writing a brief for each:

    graph = load_curriculum("curriculum/")            # a learning-research style export, JSON files only
    spec = build_spec(graph, "science.biology.living_dead_never_alive")
    specs = build_specs(graph, subjects=("science",))  # every eligible skill

Why it is shaped this way:

- **Sources, not claims.** The curriculum states objectives, not sentences a child should hear. A spec therefore holds
  `passages` (where the programme speaks of the skill: a provenance reference or a mapped objective's own words, each with
  its source slug) and leaves the author to write claims, each citing one of them. A claim no passage covers is the
  author's own knowledge and stays `unchecked`; the judge (not this module) separates the two.
- **Misconceptions become contrasts.** A `misconception-of` edge gives wrong beliefs with a probe and a response, which
  are what a lesson's wrong versions and a judge's "does it correct this?" check need.
- **Limits by band, never age.** The number of sentences and words follows the lesson README's table by band.
- **Only factual or conceptual skills** are eligible: a procedural or fluency skill is practised, not read aloud.
- **No people, no places**: a spec carries ids, slugs, references and curriculum text only. The curriculum text is the
  caller's own files; nothing here ships any.

Standard library only.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from strata_python.lessons import MAX_SECONDARY_SKILLS

__all__ = [
    "ELIGIBLE_FORMS",
    "Graph",
    "LessonSpec",
    "Limits",
    "Misconception",
    "Passage",
    "build_spec",
    "build_specs",
    "eligible",
    "limits_for",
    "load_curriculum",
]

ELIGIBLE_FORMS = ("factual", "conceptual")


@dataclass(frozen=True)
class Passage:
    """A place the curriculum speaks of the skill. `text` is empty where only a reference is known."""

    source: str
    ref: str
    authority: str = ""
    text: str = ""


@dataclass(frozen=True)
class Misconception:
    """A wrong belief about the skill, with how to spot it and what to say."""

    id: str
    title: str
    description: str
    probe: str = ""
    response: str = ""
    passages: tuple[Passage, ...] = ()


@dataclass(frozen=True)
class Limits:
    """How much a lesson at a band may say."""

    max_sentences: int
    max_words: int
    max_claims: int


@dataclass(frozen=True)
class LessonSpec:
    """Everything an author and a judge are given for one skill. Plain data, so it can be stored and compared."""

    skill: str
    title: str
    band: str
    form: str
    description: str
    passages: tuple[Passage, ...]
    misconceptions: tuple[Misconception, ...] = ()
    transfer_forms: tuple[str, ...] = ()
    limits: Limits = field(default_factory=lambda: Limits(3, 20, 4))
    also: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Claims: the five hand-written first lessons carry 3-4 one-clause claims in 12-20 words, so four is the floor's cap.
# Lesson README, "What a lesson carries": 2-3 one-clause sentences (about 20 words) from L0.1 to L0.3, 4-6 sentences up
# to 60 words at L0.4-L1.1. Beyond L1.1 the README says nothing, so the next step is this module's own, to be revised.
_LIMITS = (("L0.3", Limits(3, 20, 4)), ("L1.1", Limits(6, 60, 4)))
_LATER = Limits(8, 100, 5)


def limits_for(band: str) -> Limits:
    """The limits for a band named like `L0.4`; an unknown or later band gets the widest."""
    try:
        key = _band_key(band)
    except ValueError:
        return _LATER
    for top, limits in _LIMITS:
        if key <= _band_key(top):
            return limits
    return _LATER


def _band_key(band: str) -> tuple[int, int]:
    if not band.startswith("L"):
        raise ValueError(band)
    major, _, minor = band[1:].partition(".")
    return int(major), int(minor or 0)


@dataclass
class Graph:
    """The parts of a curriculum export a spec reads, indexed."""

    skills: dict[str, Mapping[str, Any]] = field(default_factory=lambda: {})
    misconceptions: dict[str, Mapping[str, Any]] = field(default_factory=lambda: {})
    # misconception id lists by skill id, from `misconception-of` edges
    misconception_of: dict[str, list[str]] = field(default_factory=lambda: {})
    # mapped objectives by skill id: (framework source slug, objective code, objective text)
    objectives: dict[str, list[tuple[str, str, str]]] = field(default_factory=lambda: {})
    subject_of: dict[str, str] = field(default_factory=lambda: {})


def _read(path: Path) -> Mapping[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return cast("Mapping[str, Any]", data)


def _rows(path: Path, data: Mapping[str, Any], key: str) -> list[Mapping[str, Any]]:
    """The list of objects under `key`, or `ValueError` naming the file: a null or a non-object row would otherwise crash
    later with no hint which file of a whole export held it."""
    value = data.get(key)
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(r, dict) for r in cast("list[Any]", value)):
        raise ValueError(f"{path}: {key!r} must be a list of objects")
    return cast("list[Mapping[str, Any]]", value)


def _need(path: Path, row: Mapping[str, Any], key: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: a row has no {key!r}: {dict(row)!r}"[:300])
    return value


def _s(value: Any) -> str:
    """A text field: a JSON null is empty, never the word 'None'."""
    return "" if value is None else str(value)


def load_curriculum(root: str | Path) -> Graph:
    """Read `subjects/*/*/nodes.json`, their `edges.json` and `mappings/*.json` under a curriculum folder.

    `FileNotFoundError` if there is no `subjects/` folder, so a mistyped path fails loudly instead of giving an empty
    graph that a bulk run would turn into zero specs; `ValueError` names the file of a malformed row.
    """
    base = Path(root)
    if not (base / "subjects").is_dir():
        raise FileNotFoundError(f"{base}: no 'subjects' folder, so not a curriculum export")
    graph = Graph()
    for nodes_path in sorted((base / "subjects").glob("*/*/nodes.json")):
        subject = nodes_path.parent.parent.name
        nodes = _read(nodes_path)
        for skill in _rows(nodes_path, nodes, "skills"):
            sid = _need(nodes_path, skill, "id")
            graph.skills[sid] = skill
            graph.subject_of[sid] = subject
        for misc in _rows(nodes_path, nodes, "misconceptions"):
            graph.misconceptions[_need(nodes_path, misc, "id")] = misc
        edges_path = nodes_path.with_name("edges.json")
        if edges_path.exists():
            for edge in _rows(edges_path, _read(edges_path), "edges"):
                if edge.get("relation") == "misconception-of":
                    graph.misconception_of.setdefault(_need(edges_path, edge, "to"), []).append(
                        _need(edges_path, edge, "from")
                    )
    for mapping_path in sorted((base / "mappings").glob("*.json")):
        mapping = _read(mapping_path)
        source = _s(mapping.get("source") or mapping.get("id") or mapping_path.stem)
        for obj in _rows(mapping_path, mapping, "objectives"):
            nodes: Any = obj.get("nodes") or []
            if not isinstance(nodes, list):
                raise ValueError(f"{mapping_path}: 'nodes' of an objective must be a list")
            for node in cast("list[Any]", nodes):
                graph.objectives.setdefault(str(node), []).append((source, _s(obj.get("code")), _s(obj.get("text"))))
    return graph


def eligible(skill: Mapping[str, Any]) -> bool:
    """Whether a skill can be taught by reading something true aloud."""
    return skill.get("knowledge_form") in ELIGIBLE_FORMS


def _passages(owner: str, provenance: Iterable[Mapping[str, Any]]) -> list[Passage]:
    """Passages from provenance rows; a row with no source names its owner (a skill or misconception id) in the error."""
    out: list[Passage] = []
    for p in provenance:
        if not p.get("source"):
            raise ValueError(f"{owner}: a provenance row has no 'source': {dict(p)!r}"[:300])
        out.append(Passage(_s(p["source"]), _s(p.get("ref")), _s(p.get("authority"))))
    return out


def _misconception(mid: str, m: Mapping[str, Any]) -> Misconception:
    return Misconception(
        mid,
        _s(m.get("title")),
        _s(m.get("description")),
        _s(m.get("diagnostic_probe")),
        _s(m.get("suggested_response")),
        tuple(_passages(mid, m.get("provenance") or [])),
    )


def build_spec(graph: Graph, skill_id: str, *, also: Collection[str] = ()) -> LessonSpec:
    """The spec for one skill.

    `ValueError` if the skill is unknown or is not one a lesson can teach, if `also` breaks the lesson's own rule (at most
    two, never the skill itself, no repeats: `lessons.problems`), or if a `misconception-of` edge names a misconception
    the export does not hold (a judge would then check against less than the data says).
    """
    skill = graph.skills.get(skill_id)
    if skill is None:
        raise ValueError(f"unknown skill {skill_id!r}")
    if not eligible(skill):
        raise ValueError(f"{skill_id} is {skill.get('knowledge_form')!r}, which a read-aloud lesson cannot teach")
    if skill_id in also or len(set(also)) != len(also) or len(also) > MAX_SECONDARY_SKILLS:
        raise ValueError(f"also must name at most {MAX_SECONDARY_SKILLS} other skills, each once: {list(also)!r}")
    passages = _passages(skill_id, skill.get("provenance") or [])
    for source, code, text in graph.objectives.get(skill_id, []):
        if not text:
            continue
        # an objective that is the very row provenance cites gives that row its words; any other is a row of its own
        at = next((i for i, p in enumerate(passages) if (p.source, p.ref) == (source, code) and not p.text), None)
        if at is None:
            if Passage(source, code, "", text) not in passages:  # the same objective mapped twice is one passage
                passages.append(Passage(source, code, "", text))
        else:
            passages[at] = replace(passages[at], text=text)
    missing = [mid for mid in graph.misconception_of.get(skill_id, []) if mid not in graph.misconceptions]
    if missing:
        raise ValueError(f"{skill_id}: misconception-of edges name misconceptions not in the export: {sorted(missing)}")
    misconceptions = tuple(
        _misconception(mid, graph.misconceptions[mid]) for mid in sorted(set(graph.misconception_of.get(skill_id, [])))
    )
    band = _s(skill.get("band"))
    return LessonSpec(
        skill=skill_id,
        title=_s(skill.get("title")),
        band=band,
        form=str(skill["knowledge_form"]),
        description=_s(skill.get("description")),
        passages=tuple(passages),
        misconceptions=misconceptions,
        transfer_forms=tuple(_s(t) for t in cast("list[Any]", skill.get("transfer_forms") or [])),
        limits=limits_for(band),
        also=tuple(also),
    )


def build_specs(graph: Graph, *, subjects: Collection[str] = ()) -> list[LessonSpec]:
    """A spec for every eligible skill (of the named subjects, if given), easiest band first."""
    out = [
        build_spec(graph, sid)
        for sid, skill in graph.skills.items()
        if eligible(skill) and (not subjects or graph.subject_of.get(sid) in subjects)
    ]
    out.sort(key=lambda s: (_safe_key(s.band), s.skill))
    return out


def _safe_key(band: str) -> tuple[int, int]:
    try:
        return _band_key(band)
    except ValueError:
        return (99, 0)
