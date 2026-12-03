"""Typed loader, DAG queries, and cross-subject pacing gate for slim runtime curriculum bundles.

Consumes the condensed JSON bundles exported by `learning-research/curriculum/tools/export_bundle.py`
(`curriculum/schema/bundle.schema.json`), providing one shared implementation for Flashtap and any
future learning app.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from collections.abc import Callable, Collection
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class Relation(StrEnum):
    """Canonical curriculum graph relations (`taxonomies/domains/learning` Stage 2)."""

    PREREQUISITE_STRONG = "prerequisite-strong"
    FACILITATES = "facilitates"
    PART_OF = "part-of"
    SPIRALS_INTO = "spirals-into"
    CROSS_LINK = "cross-link"
    CONFOUNDED_BY = "confounded-by"
    MISCONCEPTION_OF = "misconception-of"


class InclusionRole(StrEnum):
    """Canonical curriculum inclusion roles (`taxonomies/domains/learning` Stage 2 + 2e)."""

    STATUTORY_CORE = "statutory-core"
    OFFICIAL_GUIDANCE = "official-guidance"
    DEPTH_ENRICHMENT = "depth-enrichment"
    BREADTH_ENRICHMENT = "breadth-enrichment"
    PREREQUISITE_BRIDGE = "prerequisite-bridge"
    OPTIONAL_TRACK = "optional-track"


class BundleMeta(_Strict):
    schema_version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    implementation: str = Field(pattern=r"^[a-z][a-z0-9-]+$")
    source_commit: str = Field(min_length=7)
    content_hash: str = Field(pattern=r"^[0-9a-f]{16,64}$")


class ProgressionBand(_Strict):
    """An ordered cross-subject subdivision of a progression level (`progression-band`)."""

    id: str = Field(pattern=r"^L[0-6]\.[1-9]$")
    level: str = Field(pattern=r"^L[0-6]$")
    order: int = Field(ge=0)
    title: str = Field(min_length=1)


class Subject(_Strict):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    inclusion_role: InclusionRole


class Strand(_Strict):
    id: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    title: str = Field(min_length=1)


class Skill(_Strict):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    strand: str = Field(min_length=1)
    subject: str = Field(min_length=1)
    level: str = Field(pattern=r"^L[0-6]$")
    band: str = Field(pattern=r"^L[0-6]\.[1-9]$")
    inclusion_role: InclusionRole
    parent_skill: str | None = None


class Edge(_Strict):
    source: str = Field(alias="from", min_length=1)
    target: str = Field(alias="to", min_length=1)
    relation: Relation


class Misconception(_Strict):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    skills: tuple[str, ...] = Field(min_length=1)


class Objective(_Strict):
    id: str = Field(min_length=1)
    framework: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    area: str = Field(min_length=1)
    text: str = Field(min_length=1)
    skills: tuple[str, ...] = Field(min_length=1)


def compute_content_hash(raw_bundle: dict[str, Any]) -> str:
    """Compute the canonical 16-hex-char SHA-256 digest of a bundle payload (excluding `meta`)."""
    payload = {k: v for k, v in raw_bundle.items() if k != "meta"}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def _check_acyclic(edges: tuple[Edge, ...], relation: Relation) -> None:
    adj: dict[str, list[str]] = defaultdict(list)
    nodes: set[str] = set()
    for e in edges:
        if e.relation == relation:
            adj[e.source].append(e.target)
            nodes.add(e.source)
            nodes.add(e.target)
    color: dict[str, int] = {}
    for start in sorted(nodes):
        if color.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        color[start] = 1
        while stack:
            node, idx = stack[-1]
            nbrs = adj.get(node, [])
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                nxt = nbrs[idx]
                c = color.get(nxt, 0)
                if c == 1:
                    raise ValueError(f"Cycle detected in `{relation.value}` edges involving `{nxt}`")
                if c == 0:
                    color[nxt] = 1
                    stack.append((nxt, 0))
            else:
                color[node] = 2
                stack.pop()


class CurriculumBundle(_Strict):
    """Validated, immutable runtime curriculum bundle with indexed DAG & band queries."""

    meta: BundleMeta
    bands: tuple[ProgressionBand, ...]
    subjects: tuple[Subject, ...]
    strands: tuple[Strand, ...]
    skills: tuple[Skill, ...]
    edges: tuple[Edge, ...]
    misconceptions: tuple[Misconception, ...]
    objectives: tuple[Objective, ...]

    @model_validator(mode="after")
    def _check_integrity(self) -> CurriculumBundle:
        band_by_id: dict[str, ProgressionBand] = {}
        prev_order = -1
        for b in self.bands:
            if b.id in band_by_id:
                raise ValueError(f"Duplicate band id `{b.id}`")
            if not b.id.startswith(f"{b.level}."):
                raise ValueError(f"Band `{b.id}` does not match level `{b.level}`")
            if b.order <= prev_order:
                raise ValueError(f"Band `{b.id}` order {b.order} must strictly increase (prev {prev_order})")
            prev_order = b.order
            band_by_id[b.id] = b

        subject_ids: set[str] = set()
        for subj in self.subjects:
            if subj.id in subject_ids:
                raise ValueError(f"Duplicate subject id `{subj.id}`")
            subject_ids.add(subj.id)

        strand_ids: set[str] = set()
        for st in self.strands:
            if st.id in strand_ids:
                raise ValueError(f"Duplicate strand id `{st.id}`")
            if st.subject not in subject_ids:
                raise ValueError(f"Strand `{st.id}` references unknown subject `{st.subject}`")
            strand_ids.add(st.id)

        skill_by_id: dict[str, Skill] = {}
        for sk in self.skills:
            if sk.id in skill_by_id:
                raise ValueError(f"Duplicate skill id `{sk.id}`")
            if sk.subject not in subject_ids:
                raise ValueError(f"Skill `{sk.id}` references unknown subject `{sk.subject}`")
            if sk.strand not in strand_ids:
                raise ValueError(f"Skill `{sk.id}` references unknown strand `{sk.strand}`")
            if sk.band not in band_by_id:
                raise ValueError(f"Skill `{sk.id}` references unknown band `{sk.band}`")
            if band_by_id[sk.band].level != sk.level:
                raise ValueError(f"Skill `{sk.id}` band `{sk.band}` does not match level `{sk.level}`")
            skill_by_id[sk.id] = sk

        for e in self.edges:
            if e.source not in skill_by_id:
                raise ValueError(f"Edge references unknown source skill `{e.source}`")
            if e.target not in skill_by_id:
                raise ValueError(f"Edge references unknown target skill `{e.target}`")
            if e.source == e.target:
                raise ValueError(f"Self-loop edge on `{e.source}`")
            if e.relation == Relation.PREREQUISITE_STRONG:
                b_from = band_by_id[skill_by_id[e.source].band].order
                b_to = band_by_id[skill_by_id[e.target].band].order
                if b_from > b_to:
                    raise ValueError(
                        f"Band monotonicity violation: `{e.source}` ({skill_by_id[e.source].band}) -> "
                        f"`{e.target}` ({skill_by_id[e.target].band})"
                    )

        _check_acyclic(self.edges, Relation.PREREQUISITE_STRONG)

        mc_ids: set[str] = set()
        for mc in self.misconceptions:
            if mc.id in mc_ids:
                raise ValueError(f"Duplicate misconception id `{mc.id}`")
            mc_ids.add(mc.id)
            for sid in mc.skills:
                if sid not in skill_by_id:
                    raise ValueError(f"Misconception `{mc.id}` references unknown skill `{sid}`")

        for obj in self.objectives:
            for sid in obj.skills:
                if sid not in skill_by_id:
                    raise ValueError(f"Objective `{obj.id}` references unknown skill `{sid}`")

        return self

    @cached_property
    def skills_by_id(self) -> dict[str, Skill]:
        return {s.id: s for s in self.skills}

    @cached_property
    def bands_by_id(self) -> dict[str, ProgressionBand]:
        return {b.id: b for b in self.bands}

    @cached_property
    def band_indices(self) -> dict[str, int]:
        return {b.id: i for i, b in enumerate(self.bands)}

    @cached_property
    def subjects_by_id(self) -> dict[str, Subject]:
        return {s.id: s for s in self.subjects}

    @cached_property
    def strands_by_id(self) -> dict[str, Strand]:
        return {s.id: s for s in self.strands}

    @cached_property
    def misconceptions_by_id(self) -> dict[str, Misconception]:
        return {m.id: m for m in self.misconceptions}

    @cached_property
    def _incoming(self) -> dict[tuple[str, Relation], tuple[str, ...]]:
        grouped: dict[tuple[str, Relation], list[str]] = defaultdict(list)
        for e in self.edges:
            grouped[(e.target, e.relation)].append(e.source)
        return {k: tuple(sorted(v)) for k, v in grouped.items()}

    @cached_property
    def _outgoing(self) -> dict[tuple[str, Relation], tuple[str, ...]]:
        grouped: dict[tuple[str, Relation], list[str]] = defaultdict(list)
        for e in self.edges:
            grouped[(e.source, e.relation)].append(e.target)
        return {k: tuple(sorted(v)) for k, v in grouped.items()}

    def prerequisites(self, skill_id: str, *, relation: Relation = Relation.PREREQUISITE_STRONG) -> tuple[str, ...]:
        """Direct prerequisite skill IDs pointing into `skill_id`."""
        return self._incoming.get((skill_id, relation), ())

    def dependents(self, skill_id: str, *, relation: Relation = Relation.PREREQUISITE_STRONG) -> tuple[str, ...]:
        """Direct dependent skill IDs that require `skill_id`."""
        return self._outgoing.get((skill_id, relation), ())

    def ancestors(self, skill_id: str) -> frozenset[str]:
        """All transitive `prerequisite-strong` ancestor skill IDs of `skill_id`."""
        seen: set[str] = set()
        queue: deque[str] = deque(self.prerequisites(skill_id))
        while queue:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            queue.extend(self.prerequisites(cur))
        return frozenset(seen)

    def stages_of(self, skill_id: str) -> tuple[str, ...]:
        """Sorted unique framework stage labels mapped onto `skill_id` (for reporting only)."""
        return tuple(sorted({o.stage for o in self.objectives if skill_id in o.skills}))

    def active_skills(self, optional_tracks: Collection[str] = ()) -> tuple[Skill, ...]:
        """Skills active for a learner: all non-optional-track skills plus opted-in optional tracks."""
        opted = set(optional_tracks)
        return tuple(s for s in self.skills if s.inclusion_role != InclusionRole.OPTIONAL_TRACK or s.subject in opted)


def load_bundle(path: str | Path, *, verify_hash: bool = True) -> CurriculumBundle:
    """Load and validate a slim runtime curriculum bundle JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if verify_hash:
        expected = compute_content_hash(raw)
        actual = raw.get("meta", {}).get("content_hash")
        if actual != expected:
            raise ValueError(
                f"Curriculum bundle content_hash mismatch in {path}: expected `{expected}`, got `{actual}`"
            )
    return CurriculumBundle.model_validate(raw)


def reached_band(
    bundle: CurriculumBundle,
    shown: Callable[[str], bool],
    *,
    implemented_skills: Collection[str] | None = None,
    optional_tracks: Collection[str] = (),
    overall_share: float = 2 / 3,
    subject_floor: float = 0.5,
) -> int:
    """Cross-subject `pacing-gate`: return the furthest band index open to a learner.

    A band `b > 0` opens when the preceding non-empty band has:
    - at least `overall_share` of its active implemented skills `shown`, AND
    - at least `subject_floor` of the active implemented skills in every core subject
      (non-`optional-track`) present in that band `shown`.

    Judged from the immediately preceding populated band only, so a skill forgotten far back
    never closes a later band. Returns `0` when no later band is open (or when `bundle.bands`
    is empty).
    """
    if not bundle.bands:
        return 0
    if not (0.0 <= overall_share <= 1.0):
        raise ValueError(f"overall_share must be in [0, 1], got {overall_share}")
    if not (0.0 <= subject_floor <= 1.0):
        raise ValueError(f"subject_floor must be in [0, 1], got {subject_floor}")

    impl_set = set(implemented_skills) if implemented_skills is not None else None
    active = [s for s in bundle.active_skills(optional_tracks) if impl_set is None or s.id in impl_set]

    by_band: dict[int, list[Skill]] = defaultdict(list)
    for sk in active:
        by_band[bundle.band_indices[sk.band]].append(sk)

    def _band_passed(band_idx: int) -> bool:
        skills_in_band = by_band.get(band_idx, [])
        if not skills_in_band:
            return True
        shown_count = sum(1 for sk in skills_in_band if shown(sk.id))
        if shown_count < overall_share * len(skills_in_band):
            return False
        # Per-subject floor across core subjects present in this band
        by_core_subj: dict[str, list[Skill]] = defaultdict(list)
        for sk in skills_in_band:
            if sk.inclusion_role != InclusionRole.OPTIONAL_TRACK:
                by_core_subj[sk.subject].append(sk)
        for subj_skills in by_core_subj.values():
            subj_shown = sum(1 for sk in subj_skills if shown(sk.id))
            if subj_shown < subject_floor * len(subj_skills):
                return False
        return True

    for band_idx in range(len(bundle.bands) - 1, 0, -1):
        # Find the immediately preceding populated band
        prev = band_idx - 1
        while prev > 0 and not by_band.get(prev):
            prev -= 1
        if by_band.get(prev) and _band_passed(prev):
            return band_idx
    return 0


__all__ = [
    "BundleMeta",
    "CurriculumBundle",
    "Edge",
    "InclusionRole",
    "Misconception",
    "Objective",
    "ProgressionBand",
    "Relation",
    "Skill",
    "Strand",
    "Subject",
    "compute_content_hash",
    "load_bundle",
    "reached_band",
]
