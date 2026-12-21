"""Pure policy helpers for the WIP-capped, easiest-first `trial` canary lifecycle.

Zero SQLAlchemy or FastAPI imports so schedulers, authoring tools, and tests can share the same gate, queue ordering,
and T1/T2 evaluation rules. Exports shared ecosystem defaults (exposure rates, learner mastery thresholds, and triage
bucket labels) consumed by learning-app schedulers alongside `TrialConfig`; note `DEFAULT_T1_MASTERY_THRESHOLD` gates
learner eligibility (`p(primary_skill) >= 0.80`), distinct from `DEFAULT_T1_PASS_RATE` (step-0 pass accuracy)."""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard, cast

DEFAULT_TRIAL_MAX_ACTIVE = 4
DEFAULT_TRIAL_MAX_PER_BAND: int = 2
DEFAULT_T1_MIN_ATTEMPTS = 3
DEFAULT_T1_MAX_ATTEMPTS = 5
DEFAULT_T1_PASS_RATE = 0.80
DEFAULT_T1_MASTERY_THRESHOLD = 0.80
DEFAULT_T2_MIN_ATTEMPTS = 6
DEFAULT_T2_MAX_ATTEMPTS = 10
DEFAULT_T2_MIN_ACCURACY_GAP = -0.25
DEFAULT_T2_MIN_ACCURACY = 0.40
DEFAULT_T1_EXPOSURE = 0.12
DEFAULT_T2_EXPOSURE = 0.22
DEFAULT_NOVICE_MASTERY_THRESHOLD = 0.30
DEFAULT_NOVICE_LEAK_MIN_ATTEMPTS = 2
DEFAULT_NOVICE_LEAK_MIN_ACCURACY = 0.80
DEFAULT_NOVICE_CHANCE_RATE = 0.25
DEFAULT_NOVICE_LEAK_EXCESS = 0.30

TRIAL_STAGES = ("calibration", "ramp")
TRIAGE_BUCKETS = ("perfect_review", "clean_with_notes", "template_curable", "upstream_content", "code_bug")

TrialStage = Literal["calibration", "ramp"]
TriageBucket = Literal["perfect_review", "clean_with_notes", "template_curable", "upstream_content", "code_bug"]
TrialAction = Literal["continue", "advance_to_ramp", "promote", "quarantine"]

_UNKNOWN_BAND_RANK = 999
_BAND_RE = re.compile(r"^[Bb]?(\d+)$")


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_zero_defects(value: object) -> bool:
    if _is_strict_int(value):
        return value == 0
    if isinstance(value, list | tuple):
        return len(cast("list[Any] | tuple[Any, ...]", value)) == 0
    return False


def _distinct_families(raw: object) -> set[str]:
    if not isinstance(raw, list | tuple | set | frozenset):
        return set()
    families: set[str] = set()
    for item in cast("list[Any] | tuple[Any, ...] | set[Any] | frozenset[Any]", raw):
        if isinstance(item, str):
            norm = item.strip().lower()
            if norm:
                families.add(norm)
    return families


def is_perfect_review(review_summary: Mapping[str, Any] | None) -> bool:
    """Return True only when a revision passed every automated check with zero defects across >=2 model families.

    Fails closed when any required key (`verify_errors`, `verify_warnings`, `render_defects`, `review_findings`,
    `sanity_ok`, `model_families`) is missing, malformed, or uses a boolean where an integer count is expected."""
    if not isinstance(review_summary, Mapping) or not review_summary:
        return False
    if "ok" in review_summary and review_summary["ok"] is not True:
        return False
    if "perfect_review" in review_summary and review_summary["perfect_review"] is not True:
        return False
    if "triage_bucket" in review_summary and review_summary["triage_bucket"] != "perfect_review":
        return False
    verify_errors = review_summary.get("verify_errors")
    verify_warnings = review_summary.get("verify_warnings")
    if not _is_strict_int(verify_errors) or verify_errors != 0:
        return False
    if not _is_strict_int(verify_warnings) or verify_warnings != 0:
        return False
    if not _is_zero_defects(review_summary.get("render_defects")):
        return False
    if not _is_zero_defects(review_summary.get("review_findings")):
        return False
    if review_summary.get("sanity_ok") is not True:
        return False
    return len(_distinct_families(review_summary.get("model_families"))) >= 2


def band_rank(band: int | str | None) -> int:
    """Return numeric pathway-band order (`B0` -> 0, `B7` -> 7); unknown bands sort last."""
    if band is None or isinstance(band, bool):
        return _UNKNOWN_BAND_RANK
    if isinstance(band, int):
        return band if band >= 0 else _UNKNOWN_BAND_RANK
    m = _BAND_RE.match(band.strip())
    if m is None:
        return _UNKNOWN_BAND_RANK
    return int(m.group(1))


def _band_key(band: int | str | None) -> str:
    rank = band_rank(band)
    if rank != _UNKNOWN_BAND_RANK:
        return f"B{rank}"
    return "unknown"


@dataclass(frozen=True, slots=True)
class TrialCandidate:
    """A `perfect_review` revision eligible to enter a WIP-capped trial slot."""

    template_id: str
    version: int
    band: int | str | None = None
    is_live_refinement: bool = False
    skill_served: bool = False
    queue_reason: str = ""


@dataclass(frozen=True, slots=True)
class ActiveTrial:
    """A currently active trial (unpublished `status="trial"` or live with `trial_version` set)."""

    template_id: str
    band: int | str | None = None


def trial_queue_key(candidate: TrialCandidate) -> tuple[int, int, int, str, int]:
    """Order live refinements easiest-first (`B0 -> B7`), then unpublished easiest-first (unserved skills first)."""
    return (
        0 if candidate.is_live_refinement else 1,
        band_rank(candidate.band),
        0 if candidate.is_live_refinement else (1 if candidate.skill_served else 0),
        candidate.template_id,
        -candidate.version,
    )


def select_trial_slots(
    candidates: Sequence[TrialCandidate],
    active: Sequence[ActiveTrial] = (),
    *,
    max_active: int = DEFAULT_TRIAL_MAX_ACTIVE,
    max_per_band: int | None = DEFAULT_TRIAL_MAX_PER_BAND,
) -> list[TrialCandidate]:
    """Select queued revisions to fill open trial slots under global and optional per-band WIP caps.

    Ahead-of-band candidates are intentionally allowed once earlier bands are active or graduated because ordering
    is strictly easiest-first (`B0 -> B7`) with live refinements ahead of unpublished drafts."""
    if not _is_strict_int(max_active) or max_active < 0:
        raise ValueError(f"max_active must be a non-negative integer, got {max_active!r}.")
    if max_per_band is not None and (not _is_strict_int(max_per_band) or max_per_band < 0):
        raise ValueError(f"max_per_band must be None or a non-negative integer, got {max_per_band!r}.")

    active_ids = {item.template_id for item in active}
    slots_open = max_active - len(active)
    if slots_open <= 0 or max_per_band == 0:
        return []

    band_counts: dict[str, int] = {}
    for item in active:
        key = _band_key(item.band)
        band_counts[key] = band_counts.get(key, 0) + 1

    selected: list[TrialCandidate] = []
    seen_ids = set(active_ids)
    for cand in sorted(candidates, key=trial_queue_key):
        if len(selected) >= slots_open:
            break
        if cand.template_id in seen_ids:
            continue
        bkey = _band_key(cand.band)
        if max_per_band is not None and band_counts.get(bkey, 0) >= max_per_band:
            continue
        selected.append(cand)
        seen_ids.add(cand.template_id)
        band_counts[bkey] = band_counts.get(bkey, 0) + 1
    return selected


@dataclass(frozen=True, slots=True)
class TrialConfig:
    """Thresholds for T1 calibration, T2 ramp promotion, and safety tripwires."""

    t1_min_attempts: int = DEFAULT_T1_MIN_ATTEMPTS
    t1_max_attempts: int = DEFAULT_T1_MAX_ATTEMPTS
    t1_pass_rate: float = DEFAULT_T1_PASS_RATE
    t2_min_attempts: int = DEFAULT_T2_MIN_ATTEMPTS
    t2_max_attempts: int = DEFAULT_T2_MAX_ATTEMPTS
    t2_min_accuracy_gap: float = DEFAULT_T2_MIN_ACCURACY_GAP
    t2_min_accuracy: float = DEFAULT_T2_MIN_ACCURACY
    max_mastered_misses: int = 2
    max_left_count: int = 2
    max_sad_count: int = 2
    novice_leak_min_attempts: int = DEFAULT_NOVICE_LEAK_MIN_ATTEMPTS
    novice_leak_min_accuracy: float = DEFAULT_NOVICE_LEAK_MIN_ACCURACY
    novice_chance_rate: float = DEFAULT_NOVICE_CHANCE_RATE
    novice_leak_excess: float = DEFAULT_NOVICE_LEAK_EXCESS

    def __post_init__(self) -> None:
        if self.t1_min_attempts < 1 or self.t1_max_attempts < self.t1_min_attempts:
            raise ValueError("Require 1 <= t1_min_attempts <= t1_max_attempts.")
        if self.t2_min_attempts < 1 or self.t2_max_attempts < self.t2_min_attempts:
            raise ValueError("Require 1 <= t2_min_attempts <= t2_max_attempts.")
        if not 0.0 <= self.t1_pass_rate <= 1.0:
            raise ValueError("t1_pass_rate must be between 0.0 and 1.0.")
        if not 0.0 <= self.t2_min_accuracy <= 1.0:
            raise ValueError("t2_min_accuracy must be between 0.0 and 1.0.")
        if not 0.0 <= self.novice_leak_min_accuracy <= 1.0 or not 0.0 <= self.novice_chance_rate <= 1.0:
            raise ValueError("novice leak thresholds must be between 0.0 and 1.0.")
        if self.max_mastered_misses < 1 or self.max_left_count < 1 or self.max_sad_count < 1:
            raise ValueError("Tripwire counts must be >= 1.")
        if self.novice_leak_min_attempts < 1:
            raise ValueError("novice_leak_min_attempts must be >= 1.")


@dataclass(frozen=True, slots=True)
class TrialDecision:
    """Outcome of evaluating an active trial's `trial_meta` counters."""

    action: TrialAction
    stage: TrialStage
    reason: str | None = None


def initial_trial_meta(
    *,
    stage: TrialStage = "calibration",
    started_at: datetime.datetime | None = None,
    perfect_review: Mapping[str, Any] | None = None,
    prior_live_version: int | None = None,
    queue_reason: str = "",
) -> dict[str, Any]:
    """Create a well-formed initial `trial_meta` dictionary matching the canary telemetry schema."""
    ts = (
        (started_at.replace(tzinfo=datetime.UTC) if started_at.tzinfo is None else started_at.astimezone(datetime.UTC))
        if started_at is not None
        else datetime.datetime.now(datetime.UTC)
    )
    return {
        "stage": stage,
        "started_at": ts.isoformat(),
        "perfect_review": None if perfect_review is None else dict(perfect_review),
        "t1_pass": 0,
        "t1_miss": 0,
        "t2_seen": 0,
        "t2_right": 0,
        "left_count": 0,
        "sad_count": 0,
        "runtime_errors": 0,
        "leak_flags": 0,
        "prior_live_version": prior_live_version,
        "queue_reason": queue_reason,
    }


def _nonneg_int(meta: Mapping[str, Any], key: str) -> int:
    raw = meta.get(key, 0)
    if not _is_strict_int(raw) or raw < 0:
        raise ValueError(f"trial_meta[{key!r}] must be a non-negative integer, got {raw!r}.")
    return raw


def _leak_count(meta: Mapping[str, Any]) -> int:
    raw = meta.get("leak_flags", 0)
    if _is_strict_int(raw) and raw >= 0:
        return raw
    if isinstance(raw, list | tuple):
        return len(cast("list[Any] | tuple[Any, ...]", raw))
    raise ValueError(f"trial_meta['leak_flags'] must be a non-negative integer or list, got {raw!r}.")


def evaluate_trial_progress(
    meta: Mapping[str, Any],
    *,
    config: TrialConfig | None = None,
    ahead_of_band: bool = False,
) -> TrialDecision:
    """Evaluate T1 calibration, T2 ramp graduation, ahead-of-band direct-T2 fallback, and safety tripwires.

    Tripwires are always evaluated before stage transitions so runtime errors, repeated mastered misses, abandonments,
    sad ratings, or novice answer leaks quarantine immediately."""
    cfg = config or TrialConfig()
    raw_stage = meta.get("stage", "calibration")
    if raw_stage not in TRIAL_STAGES:
        raise ValueError(f"trial_meta['stage'] must be one of {', '.join(TRIAL_STAGES)}, got {raw_stage!r}.")
    stage: TrialStage = raw_stage

    t1_pass = _nonneg_int(meta, "t1_pass")
    t1_miss = _nonneg_int(meta, "t1_miss")
    t2_seen = _nonneg_int(meta, "t2_seen")
    t2_right = _nonneg_int(meta, "t2_right")
    left_count = _nonneg_int(meta, "left_count")
    sad_count = _nonneg_int(meta, "sad_count")
    runtime_errors = _nonneg_int(meta, "runtime_errors")
    leak_flags = _leak_count(meta)
    novice_hard_seen = _nonneg_int(meta, "novice_hard_seen")
    novice_hard_right = _nonneg_int(meta, "novice_hard_right")

    if t2_right > t2_seen:
        raise ValueError(f"trial_meta['t2_right'] ({t2_right}) cannot exceed t2_seen ({t2_seen}).")
    if novice_hard_right > novice_hard_seen:
        raise ValueError(
            f"trial_meta['novice_hard_right'] ({novice_hard_right}) cannot exceed novice_hard_seen ({novice_hard_seen})."
        )

    if runtime_errors >= 1:
        return TrialDecision(action="quarantine", stage=stage, reason="runtime_error")
    if t1_miss >= cfg.max_mastered_misses:
        return TrialDecision(action="quarantine", stage=stage, reason="mastered_misses")
    if sad_count >= cfg.max_sad_count:
        return TrialDecision(action="quarantine", stage=stage, reason="sad_ratings")
    if sad_count >= 1 and t1_miss >= 1:
        return TrialDecision(action="quarantine", stage=stage, reason="sad_rating_with_mastered_miss")
    if left_count >= cfg.max_left_count:
        return TrialDecision(action="quarantine", stage=stage, reason="repeated_abandonment")

    raw_chance = meta.get("novice_chance_rate", cfg.novice_chance_rate)
    if isinstance(raw_chance, bool) or not isinstance(raw_chance, int | float) or not 0.0 <= raw_chance <= 1.0:
        raise ValueError(f"trial_meta['novice_chance_rate'] must be in [0.0, 1.0], got {raw_chance!r}.")
    chance_rate = float(raw_chance)
    raw_expected = meta.get("t2_expected_right")
    if raw_expected is not None and (
        isinstance(raw_expected, bool) or not isinstance(raw_expected, int | float) or raw_expected < 0
    ):
        raise ValueError(f"trial_meta['t2_expected_right'] must be non-negative numeric, got {raw_expected!r}.")
    novice_leak = False
    if novice_hard_seen >= cfg.novice_leak_min_attempts:
        novice_rate = novice_hard_right / novice_hard_seen
        novice_leak = (
            novice_rate >= cfg.novice_leak_min_accuracy and (novice_rate - chance_rate) >= cfg.novice_leak_excess
        )
    if leak_flags >= 1 or novice_leak:
        return TrialDecision(action="quarantine", stage=stage, reason="answer_leak")

    t1_seen = t1_pass + t1_miss
    if stage == "calibration":
        if ahead_of_band and t1_seen == 0:
            return TrialDecision(action="advance_to_ramp", stage="ramp", reason="ahead_of_band_direct_ramp")
        if t1_seen < cfg.t1_min_attempts:
            return TrialDecision(action="continue", stage="calibration")
        if t1_pass / t1_seen >= cfg.t1_pass_rate and left_count == 0 and sad_count == 0:
            return TrialDecision(action="advance_to_ramp", stage="ramp", reason="calibration_passed")
        if t1_seen < cfg.t1_max_attempts:
            return TrialDecision(action="continue", stage="calibration", reason="awaiting_clean_calibration")
        return TrialDecision(action="quarantine", stage="calibration", reason="calibration_failed")

    if t2_seen < cfg.t2_min_attempts:
        return TrialDecision(action="continue", stage="ramp")
    t2_rate = t2_right / t2_seen
    if raw_expected is not None:
        expected_rate = float(raw_expected) / t2_seen
        gap = t2_rate - expected_rate
        accuracy_ok = gap >= cfg.t2_min_accuracy_gap or math.isclose(gap, cfg.t2_min_accuracy_gap, abs_tol=1e-12)
    else:
        accuracy_ok = t2_rate >= cfg.t2_min_accuracy
    if accuracy_ok:
        return TrialDecision(action="promote", stage="ramp", reason="ramp_passed")
    if t2_seen < cfg.t2_max_attempts:
        return TrialDecision(action="continue", stage="ramp", reason="awaiting_ramp_evidence")
    return TrialDecision(action="quarantine", stage="ramp", reason="ramp_accuracy_below_threshold")
