"""Unit tests for `strata_python.templates.trial` policy helpers."""

from __future__ import annotations

import datetime
from typing import Any

import pytest

from strata_python.templates import (
    STATUSES,
    ActiveTrial,
    TrialCandidate,
    TrialConfig,
    band_rank,
    evaluate_trial_progress,
    initial_trial_meta,
    is_perfect_review,
    select_trial_slots,
)


def _perfect(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "ok": True,
        "perfect_review": True,
        "triage_bucket": "perfect_review",
        "verify_errors": 0,
        "verify_warnings": 0,
        "render_defects": 0,
        "review_findings": 0,
        "sanity_ok": True,
        "model_families": ["anthropic", "openai"],
    }
    base.update(overrides)
    return base


def test_statuses_include_trial() -> None:
    assert STATUSES == ("draft", "reviewed", "trial", "live", "retired")


def test_is_perfect_review_strict_gate() -> None:
    assert is_perfect_review(_perfect()) is True
    assert is_perfect_review(_perfect(render_defects=[], review_findings=[])) is True
    # Optional summary keys omitted still pass when all six required fields hold.
    minimal = {
        "verify_errors": 0,
        "verify_warnings": 0,
        "render_defects": (),
        "review_findings": (),
        "sanity_ok": True,
        "model_families": ("Claude", "Gemini"),
    }
    assert is_perfect_review(minimal) is True

    # Fail-closed cases.
    assert is_perfect_review(None) is False
    assert is_perfect_review({}) is False
    assert is_perfect_review(_perfect(ok=False)) is False
    assert is_perfect_review(_perfect(perfect_review=False)) is False
    assert is_perfect_review(_perfect(triage_bucket="clean_with_notes")) is False
    assert is_perfect_review(_perfect(verify_errors=1)) is False
    assert is_perfect_review(_perfect(verify_errors=False)) is False
    assert is_perfect_review(_perfect(verify_warnings=1)) is False
    assert is_perfect_review(_perfect(verify_warnings=False)) is False
    assert is_perfect_review(_perfect(render_defects=1)) is False
    assert is_perfect_review(_perfect(render_defects=["overflow"])) is False
    assert is_perfect_review(_perfect(render_defects="none")) is False
    assert is_perfect_review(_perfect(review_findings=["minor"])) is False
    assert is_perfect_review(_perfect(review_findings=True)) is False
    assert is_perfect_review(_perfect(sanity_ok=False)) is False
    assert is_perfect_review(_perfect(sanity_ok=1)) is False
    assert is_perfect_review(_perfect(model_families=["anthropic"])) is False
    assert is_perfect_review(_perfect(model_families=["anthropic", "  Anthropic  "])) is False
    assert is_perfect_review(_perfect(model_families=["", "anthropic"])) is False
    assert is_perfect_review(_perfect(model_families="anthropic,openai")) is False
    assert is_perfect_review(_perfect(model_families=[1, 2])) is False


def test_band_rank_ordering() -> None:
    assert band_rank(0) == 0
    assert band_rank("B0") == 0
    assert band_rank("b3") == 3
    assert band_rank("10") == 10
    assert band_rank(None) == 999
    assert band_rank(True) == 999
    assert band_rank(-1) == 999
    assert band_rank("L1.2") == 999


def test_select_trial_slots_wip_and_easiest_first() -> None:
    with pytest.raises(ValueError, match="max_active"):
        select_trial_slots([], max_active=-1)
    with pytest.raises(ValueError, match="max_active"):
        select_trial_slots([], max_active=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_per_band"):
        select_trial_slots([], max_per_band=-1)

    candidates = [
        TrialCandidate("draft_b2_unserved", 1, band="B2", skill_served=False),
        TrialCandidate("draft_b0_served", 1, band="B0", skill_served=True),
        TrialCandidate("draft_b0_unserved", 1, band="B0", skill_served=False),
        TrialCandidate("draft_b10_ahead", 1, band="B10", skill_served=False),
        TrialCandidate("live_b4_ref", 2, band="B4", is_live_refinement=True),
        TrialCandidate("live_b1_ref", 3, band="B1", is_live_refinement=True),
        TrialCandidate("live_b1_ref", 2, band="B1", is_live_refinement=True),  # older duplicate ignored
        TrialCandidate("already_active", 2, band="B0", is_live_refinement=True),
    ]
    active = [ActiveTrial("already_active", band="B0")]

    picked = select_trial_slots(candidates, active, max_active=4, max_per_band=2)
    assert [(c.template_id, c.version) for c in picked] == [
        ("live_b1_ref", 3),
        ("live_b4_ref", 2),
        ("draft_b0_unserved", 1),
    ]

    # Per-band cap skips a full band so the next easiest band fills the open slot.
    picked_capped = select_trial_slots(
        [
            TrialCandidate("b0_a", 1, band="B0"),
            TrialCandidate("b0_b", 1, band="B0"),
            TrialCandidate("b1_a", 1, band="B1"),
            TrialCandidate("b7_ahead", 1, band="B7"),
        ],
        [ActiveTrial("b0_live", band="B0")],
        max_active=4,
        max_per_band=2,
    )
    assert [c.template_id for c in picked_capped] == ["b0_a", "b1_a", "b7_ahead"]

    # Ahead-of-band claims a slot once easier bands clear; all unrecognised bands share the "unknown" cap bucket.
    picked_ahead = select_trial_slots(
        [
            TrialCandidate("b_unknown_a", 1, band=None),
            TrialCandidate("b_unknown_b", 1, band=""),
            TrialCandidate("b_unknown_c", 1, band="other"),
            TrialCandidate("b5_ahead", 1, band="B5"),
        ],
        max_active=4,
        max_per_band=2,
    )
    assert [c.template_id for c in picked_ahead] == ["b5_ahead", "b_unknown_a", "b_unknown_b"]

    # No per-band cap when max_per_band=None; zero caps or full queue return [].
    assert len(select_trial_slots(candidates, active, max_active=4, max_per_band=None)) == 3
    assert select_trial_slots(candidates, active, max_active=1) == []
    assert select_trial_slots(candidates, max_per_band=0) == []


def test_initial_trial_meta_and_config_validation() -> None:
    naive = datetime.datetime(2026, 12, 21, 9, 0)
    meta = initial_trial_meta(
        started_at=naive,
        perfect_review={"verify_errors": 0},
        prior_live_version=2,
        queue_reason="live_refinement:B1",
    )
    assert meta["stage"] == "calibration"
    assert meta["started_at"] == "2026-12-21T09:00:00+00:00"
    assert meta["prior_live_version"] == 2
    assert meta["queue_reason"] == "live_refinement:B1"
    assert meta["t1_pass"] == 0
    assert meta["t2_seen"] == 0
    assert initial_trial_meta()["perfect_review"] is None

    with pytest.raises(ValueError, match="t1_min_attempts"):
        TrialConfig(t1_min_attempts=5, t1_max_attempts=3)
    with pytest.raises(ValueError, match="t2_min_attempts"):
        TrialConfig(t2_min_attempts=8, t2_max_attempts=6)
    with pytest.raises(ValueError, match="t1_pass_rate"):
        TrialConfig(t1_pass_rate=1.5)
    with pytest.raises(ValueError, match="t2_min_accuracy"):
        TrialConfig(t2_min_accuracy=-0.1)
    with pytest.raises(ValueError, match="novice leak"):
        TrialConfig(novice_chance_rate=2.0)
    with pytest.raises(ValueError, match="Tripwire counts"):
        TrialConfig(max_left_count=0)
    with pytest.raises(ValueError, match="novice_leak_min_attempts"):
        TrialConfig(novice_leak_min_attempts=0)


def test_evaluate_trial_progress_calibration_ramp_and_tripwires() -> None:
    # Calibration waits until t1_min_attempts, then advances at >= 80% with zero left/sad.
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 2, "t1_miss": 0})
    assert (d.action, d.stage) == ("continue", "calibration")

    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 3, "t1_miss": 0})
    assert (d.action, d.stage, d.reason) == ("advance_to_ramp", "ramp", "calibration_passed")

    # 1 miss in 3 -> waits (2/3 < 80%) up to t1_max_attempts; 4/5 advances.
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 2, "t1_miss": 1})
    assert (d.action, d.stage, d.reason) == ("continue", "calibration", "awaiting_clean_calibration")
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 4, "t1_miss": 1})
    assert (d.action, d.stage, d.reason) == ("advance_to_ramp", "ramp", "calibration_passed")

    # Single sad or left without misses stalls at t1_max_attempts and quarantines.
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 5, "t1_miss": 0, "sad_count": 1})
    assert (d.action, d.stage, d.reason) == ("quarantine", "calibration", "calibration_failed")
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 5, "t1_miss": 0, "left_count": 1})
    assert (d.action, d.stage, d.reason) == ("quarantine", "calibration", "calibration_failed")

    # Ahead-of-band direct-T2 fallback only triggers before any T1 attempts.
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 0, "t1_miss": 0}, ahead_of_band=True)
    assert (d.action, d.stage, d.reason) == ("advance_to_ramp", "ramp", "ahead_of_band_direct_ramp")
    d = evaluate_trial_progress({"stage": "calibration", "t1_pass": 1, "t1_miss": 0}, ahead_of_band=True)
    assert (d.action, d.stage) == ("continue", "calibration")

    # Ramp promotes on clean target-band evidence (raw accuracy or expected gap).
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 5, "t2_right": 5})
    assert (d.action, d.stage) == ("continue", "ramp")
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 6, "t2_right": 4})
    assert (d.action, d.stage, d.reason) == ("promote", "ramp", "ramp_passed")
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 6, "t2_right": 2})
    assert (d.action, d.stage, d.reason) == ("continue", "ramp", "awaiting_ramp_evidence")
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 10, "t2_right": 3})
    assert (d.action, d.stage, d.reason) == ("quarantine", "ramp", "ramp_accuracy_below_threshold")

    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 6, "t2_right": 3, "t2_expected_right": 4.2})
    assert (d.action, d.stage, d.reason) == ("promote", "ramp", "ramp_passed")
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 10, "t2_right": 3, "t2_expected_right": 8.0})
    assert (d.action, d.stage, d.reason) == ("quarantine", "ramp", "ramp_accuracy_below_threshold")
    # Exact float boundary (-0.25) is inclusive even when binary float subtraction yields -0.25000000000000006.
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 10, "t2_right": 3, "t2_expected_right": 5.5})
    assert (d.action, d.stage, d.reason) == ("promote", "ramp", "ramp_passed")
    d = evaluate_trial_progress({"stage": "ramp", "t2_seen": 10, "t2_right": 3, "t2_expected_right": 5.51})
    assert (d.action, d.stage, d.reason) == ("quarantine", "ramp", "ramp_accuracy_below_threshold")

    # Tripwires always preempt promotion or waiting.
    assert evaluate_trial_progress({"stage": "ramp", "t2_seen": 6, "t2_right": 6, "runtime_errors": 1}).reason == (
        "runtime_error"
    )
    assert evaluate_trial_progress({"stage": "calibration", "t1_pass": 3, "t1_miss": 2}).reason == "mastered_misses"
    assert evaluate_trial_progress({"stage": "ramp", "sad_count": 2}).reason == "sad_ratings"
    assert evaluate_trial_progress({"stage": "calibration", "t1_miss": 1, "sad_count": 1}).reason == (
        "sad_rating_with_mastered_miss"
    )
    assert evaluate_trial_progress({"stage": "ramp", "left_count": 2}).reason == "repeated_abandonment"
    assert evaluate_trial_progress({"stage": "ramp", "leak_flags": 1}).reason == "answer_leak"
    assert evaluate_trial_progress({"stage": "ramp", "leak_flags": ["seed:4"]}).reason == "answer_leak"
    assert (
        evaluate_trial_progress(
            {"stage": "ramp", "novice_hard_seen": 2, "novice_hard_right": 2, "novice_chance_rate": 0.25}
        ).reason
        == "answer_leak"
    )
    # High accuracy matching a 50% chance baseline is not flagged as a leak.
    assert (
        evaluate_trial_progress(
            {"stage": "ramp", "novice_hard_seen": 2, "novice_hard_right": 2, "novice_chance_rate": 0.75}
        ).action
        == "continue"
    )

    # Input validation guards.
    with pytest.raises(ValueError, match="stage"):
        evaluate_trial_progress({"stage": "other"})
    with pytest.raises(ValueError, match="t1_pass"):
        evaluate_trial_progress({"t1_pass": True})
    with pytest.raises(ValueError, match="leak_flags"):
        evaluate_trial_progress({"leak_flags": "bad"})
    with pytest.raises(ValueError, match="cannot exceed t2_seen"):
        evaluate_trial_progress({"stage": "ramp", "t2_seen": 2, "t2_right": 3})
    with pytest.raises(ValueError, match="cannot exceed novice_hard_seen"):
        evaluate_trial_progress({"novice_hard_seen": 1, "novice_hard_right": 2})
    with pytest.raises(ValueError, match="novice_chance_rate"):
        evaluate_trial_progress({"novice_chance_rate": 1.2})
    with pytest.raises(ValueError, match="t2_expected_right"):
        evaluate_trial_progress({"stage": "ramp", "t2_seen": 1, "t2_right": 1, "t2_expected_right": -1})
