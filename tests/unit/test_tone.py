"""Unit tests for strata_python.tone: tonal primitives, period-faithful enhancement, and frequency-separated AI blending."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from strata_python import tone


def _sample_bgr(h: int = 120, w: int = 160) -> tone.Image:
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur(rng.integers(25, 210, size=(h, w, 3), dtype=np.uint8), (5, 5), 0)
    # Dark corner (near black), bright highlight patch, and skin-like region
    img[:30, :40] = (4, 4, 4)
    img[90:, 120:] = (240, 238, 232)
    img[30:80, 40:100] = (120, 145, 200)  # BGR warm skin-like tone
    return np.ascontiguousarray(img)


def test_local_tone_black_pinned_keeps_pure_black_dark_while_lifting_shadows() -> None:
    L = np.zeros((100, 100), dtype=np.float32)
    L[:, 20:50] = 20.0  # deep shadow detail
    L[:, 50:80] = 50.0  # midtone
    L[:, 80:] = 90.0  # highlight

    # No-op when sliders are near zero
    assert tone.local_tone(L, 0.0, 0.0) is L

    # Unpinned lifts pure black
    unpinned = tone.local_tone(L, shadows=50.0, highlights=-30.0, pin_blacks=False)
    assert float(unpinned[50, 5]) > 5.0

    # Black-pinned keeps L=0 strictly near black while lifting L=20 shadow detail and pulling down L=90 highlight
    pinned = tone.local_tone(L, shadows=50.0, highlights=-30.0, pin_blacks=True)
    assert float(pinned[50, 5]) < 2.0
    assert float(pinned[50, 5]) < float(unpinned[50, 5]) - 5.0
    assert float(pinned[50, 35]) > 25.0
    assert float(pinned[50, 90]) < 88.0


def test_curve_knots_anchor_clarity_vignette_and_skin_guard() -> None:
    x, y = tone.curve_knots([0.2, 10.0, 50.0, 90.0, 99.8], [0.0, 15.0, 55.0, 95.0, 100.0])
    assert float(x[0]) == 0.0
    assert float(x[-1]) == 100.0
    assert np.all(np.diff(y) >= 0.0)

    # Faded blacks pulled down; flat plane returned unchanged
    faded = np.linspace(12.0, 92.0, 100, dtype=np.float32).reshape(10, 10)
    anchored = tone.anchor_black_white(faded, black_target=0.5, white_lift=1.5)
    assert float(anchored.min()) < float(faded.min())
    flat = np.full((10, 10), 50.0, dtype=np.float32)
    assert tone.anchor_black_white(flat) is flat

    # Clarity and vignette no-op and active paths
    plane = np.linspace(10.0, 90.0, 100 * 100, dtype=np.float32).reshape(100, 100)
    assert tone.clarity(plane, 0.0) is plane
    assert tone.clarity(plane, 20.0).shape == plane.shape
    assert tone.vignette(plane, 0.0) is plane
    vig = tone.vignette(plane, -20.0)
    assert float(vig[0, 0]) < float(plane[0, 0])

    # Skin guard: reddish skin rotates positively; no-skin returns 0
    L_skin = np.full((64, 64), 60.0, dtype=np.float32)
    a_red = np.full((64, 64), 22.0, dtype=np.float32)
    b_red = np.full((64, 64), 16.0, dtype=np.float32)  # hue ~36 deg (< 54)
    assert tone.skin_rotation(L_skin, a_red, b_red) > 0.0
    _a2, b2 = tone.apply_skin_guard(L_skin, a_red, b_red)
    assert float(b2.mean()) > float(b_red.mean())

    a_cool = np.full((64, 64), -10.0, dtype=np.float32)
    b_cool = np.full((64, 64), -10.0, dtype=np.float32)
    assert tone.skin_rotation(L_skin, a_cool, b_cool) == 0.0
    assert tone.apply_skin_guard(L_skin, a_cool, b_cool) == (a_cool, b_cool)

    # Vibrance no-op and active
    assert tone.apply_vibrance(a_red, b_red, 0.0) == (a_red, b_red)
    av, bv = tone.apply_vibrance(a_red, b_red, 20.0)
    assert float(np.hypot(av, bv).mean()) > float(np.hypot(a_red, b_red).mean())


def test_apply_film_look_and_apply_tone() -> None:
    bgr = _sample_bgr()
    assert tone.apply_film_look(bgr, "family_film_cinema", strength=0.0) is bgr
    assert tone.apply_film_look(bgr, "unknown_look", strength=0.5) is bgr
    looked = tone.apply_film_look(bgr, "family_film_cinema", strength=0.5)
    assert looked.shape == bgr.shape
    assert not np.array_equal(looked, bgr)

    # Grayscale input passes through apply_tone unchanged
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    assert tone.apply_tone(gray, tone.ToneParams()) is gray

    params = tone.ToneParams(
        wb_gain_rgb=(0.94, 1.0, 1.12),
        film_look="family_film_cinema",
        look_strength=0.2,
    )
    out = tone.apply_tone(bgr, params)
    assert out.shape == bgr.shape
    assert out.dtype == np.uint8


def test_plan_photo_enhance_policies() -> None:
    back = tone.plan_photo_enhance({"side": "back", "medium": "handwritten_back"})
    assert back.skip is True

    bw = tone.plan_photo_enhance({"side": "front", "medium": "bw_print", "issues": ["crushed_shadows"]})
    assert bw.skip is False
    assert bw.tone.vibrance == 0.0
    assert bw.tone.skin_guard is False

    slide = tone.plan_photo_enhance(
        {"side": "front", "medium": "slide_reversal", "lighting": "daylight_sun", "issues": ["yellow_cast"]},
        wb_gain_rgb=(0.95, 1.0, 1.1),
    )
    assert slide.skip is False
    assert slide.tone.film_look == "family_film_reversal"
    assert slide.tone.wb_amount == 0.60


def test_frequency_blend_detail_preserves_colour_and_grain() -> None:
    base = _sample_bgr(128, 160)
    # Create a heavily smoothed + colour-shifted AI stand-in (strips high-frequency grain)
    ai = cv2.GaussianBlur(base, (9, 9), 2.5)
    ai = np.clip(ai.astype(np.int16) + np.array([15, -10, 12], dtype=np.int16), 0, 255).astype(np.uint8)

    assert tone.frequency_blend_detail(base, ai, mid_alpha=0.0, sharp_alpha=0.0) is base
    blended = tone.frequency_blend_detail(base, ai, mid_alpha=0.35, grain_keep=0.90, align_flow=True)
    no_grain = tone.frequency_blend_detail(base, ai, mid_alpha=0.35, grain_keep=0.0, align_flow=False)
    assert blended.shape == base.shape
    # Low-frequency colour must stay locked to `base` (mean BGR within ~2 levels despite AI colour shift)
    assert float(np.abs(blended.mean(axis=(0, 1)) - base.mean(axis=(0, 1))).max()) < 3.0

    # High-pass grain energy with grain_keep=0.90 must stay close to base and far above grain_keep=0.0
    def grain_std(img: np.ndarray) -> float:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.std(g - cv2.GaussianBlur(g, (0, 0), 1.5)))

    base_g = grain_std(base)
    assert grain_std(blended) > 0.75 * base_g
    assert grain_std(blended) > 1.8 * grain_std(no_grain)


def test_curve_knots_keeps_white_anchor_and_pinned_local_tone_uses_gains() -> None:
    # Compressive curve must still map 100 -> 100 (white anchor preserved) and obey slope limits
    xs, ys = tone.curve_knots([5.0, 50.0, 95.0], [2.0, 30.0, 70.0])
    assert xs[0] == 0.0
    assert xs[-1] == 100.0
    assert ys[0] == 0.0
    assert ys[-1] == pytest.approx(100.0, abs=1e-4)

    # Steep single knot preserves both max slope (4.0) and (100, 100) endpoint
    xs2, ys2 = tone.curve_knots([10.0] * 9, [90.0] * 9)
    assert ys2[-1] == pytest.approx(100.0, abs=1e-4)
    slopes2 = np.diff(ys2) / np.diff(xs2)
    assert float(slopes2.max()) <= 4.0 + 1e-6
    assert float(slopes2.min()) >= 0.25 - 1e-6

    # 1x1 vignette matches positive-dimension normalization (amount=-100 -> 0.0)
    one = np.array([[50.0]], dtype=np.float32)
    assert float(tone.vignette(one, -100.0)[0, 0]) == pytest.approx(0.0, abs=1e-4)

    # Pinned local_tone scales with shadow_gain
    plane = np.full((64, 64), 22.0, dtype=np.float32)
    low_gain = tone.local_tone(plane, 50.0, 0.0, pin_blacks=True, shadow_gain=10.0)
    high_gain = tone.local_tone(plane, 50.0, 0.0, pin_blacks=True, shadow_gain=40.0)
    assert float(high_gain.mean()) > float(low_gain.mean()) + 2.0


def test_upscale_base_if_small_and_restore_upscale_grain() -> None:
    small = np.full((100, 160, 3), 120, dtype=np.uint8)
    up, ratio = tone.upscale_base_if_small(small, target_long_side=320, min_ratio=1.6)
    assert up.shape == (200, 320, 3)
    assert ratio == pytest.approx(2.0, abs=1e-4)

    # Already large enough relative to target -> untouched
    large = np.full((240, 300, 3), 120, dtype=np.uint8)
    same, same_ratio = tone.upscale_base_if_small(large, target_long_side=320, min_ratio=1.6)
    assert same is large
    assert same_ratio == 1.0

    # Native scan (upscale_ratio <= 1.1) gets zero synthetic grain
    smooth = np.full((128, 128, 3), 128, dtype=np.uint8)
    assert tone.estimate_flat_grain(smooth) == pytest.approx(0.0, abs=1e-4)
    assert tone.restore_upscale_grain(smooth, 1.0, max_target_sigma=1.4) is smooth

    # Upscaled low-res photo gets organic grain proportional to upscale_ratio
    grained = tone.restore_upscale_grain(smooth, 2.4, max_target_sigma=1.4, seed=42)
    sigma = tone.estimate_flat_grain(grained)
    assert 0.8 <= sigma <= 1.8
    # Deterministic with same seed
    assert np.array_equal(grained, tone.restore_upscale_grain(smooth, 2.4, max_target_sigma=1.4, seed=42))
