"""Shared tonal shaping, period-faithful photo enhancement, and frequency-separated AI detail blending.

Needs `strata-python[vision]` (`opencv-python-headless` and `numpy`). Extracts the reusable Lightroom-like tonal
operators from `strata-stills` (`guided_base`, `local_tone`, `curve_knots`, `clarity`, `vignette`, `skin_rotation`)
and combines them with `strata_python.film_looks` for scanned-photo restoration:

1. **Black-pinned local tone** (`local_tone(..., pin_blacks=True)`): anchors true blacks at `L = 0` while opening up
   deep shadow detail (`L = 15..35`) and rolling off harsh highlights without milky grey blacks or halos.
2. **Context-guided period enhancement** (`plan_photo_enhance`, `apply_tone`): maps `strata-models`'s `colour-estimate`
   gains + `photo-context-v1` classification (`side`, `era`, `lighting`, `issues`) into bounded tonal & partial-WB
   parameters, leaving handwritten photograph backs untouched.
3. **Frequency-separated AI detail blending** (`frequency_blend_detail`): aligns an AI-restored/upscaled pass back onto
   the classical real scan via DIS optical flow, locks 100% of low-frequency colour/tone and ~90% of real scanned film
   grain to the real scan, and gently nudges mid-frequency structural detail from the AI pass."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from strata_python import film_looks, scan

Image = NDArray[np.uint8]
FloatPlane = NDArray[np.float32]

GUIDE_EPS = 0.01
SHADOW_GAIN = 25.0
HIGHLIGHT_GAIN = 25.0
CLARITY_GAIN = 1.0
VIGNETTE_GAIN = 1.0
SKIN_HUE = 54.0
SKIN_TURN = 4.0
SLOPE = (0.25, 4.0)


@dataclass(frozen=True)
class ToneParams:
    """Parameters for classical period-faithful photo enhancement."""

    wb_gain_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    wb_amount: float = 0.45
    anchor_blacks: bool = True
    black_target: float = 0.5
    white_lift: float = 1.5
    shadows: float = 45.0
    highlights: float = -30.0
    pin_blacks: bool = True
    clarity: float = 14.0
    vibrance: float = 10.0
    skin_guard: bool = True
    film_look: str | None = None
    look_strength: float = 0.0


@dataclass(frozen=True)
class EnhancePlan:
    """Enhancement decision for one scanned photograph (front or back)."""

    skip: bool
    reason: str
    tone: ToneParams


def _u8(arr: Any) -> Image:
    return np.asarray(arr, dtype=np.uint8)


def _f32(arr: Any) -> FloatPlane:
    return np.asarray(arr, dtype=np.float32)


def guided_base(L: FloatPlane, *, eps: float = GUIDE_EPS) -> FloatPlane:
    """Edge-preserving self-guided filter base layer on a quarter-size copy of `L` (0..100), keeping halos small."""
    h, w = int(L.shape[0]), int(L.shape[1])
    small = _f32(cv2.resize(L / 100.0, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA))
    r = max(2, max(int(small.shape[0]), int(small.shape[1])) // 30)
    ksize = (2 * r + 1, 2 * r + 1)
    mi = _f32(cv2.boxFilter(small, -1, ksize))
    var = _f32(cv2.boxFilter(small * small, -1, ksize)) - mi * mi
    a_coef = var / (var + eps)
    b_coef = mi - a_coef * mi
    out = _f32(cv2.boxFilter(a_coef, -1, ksize)) * small + _f32(cv2.boxFilter(b_coef, -1, ksize))
    return _f32(cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)) * 100.0


def curve_knots(
    src_L: Sequence[float] | NDArray[np.floating[Any]],
    dst_L: Sequence[float] | NDArray[np.floating[Any]],
    *,
    slope: tuple[float, float] = SLOPE,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Monotone tone curve `(x, y)` on `L` (0..100) mapping `src_L` percentiles to `dst_L` with bounded slope."""
    src_vals = [float(v) for v in src_L]
    dst_vals = [float(v) for v in dst_L]
    xs: list[float] = [0.0]
    ys: list[float] = [0.0]
    last = 0.0
    for sv, dv in zip(src_vals, dst_vals, strict=True):
        if sv > last + 0.5 and sv < 99.5:
            xs.append(sv)
            ys.append(dv)
            last = sv
    xs.append(100.0)
    ys.append(100.0)
    dxs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    dys = [max(slope[0] * dx, min(slope[1] * dx, ys[i + 1] - ys[i])) for i, dx in enumerate(dxs)]
    # Water-fill any deficit/surplus only across segments with slope headroom so BOTH endpoints (0, 100) and slope limits hold.
    for _ in range(len(dxs)):
        rem = 100.0 - sum(dys)
        if abs(rem) <= 1e-9:
            break
        free = [
            i
            for i, (dx, dy) in enumerate(zip(dxs, dys, strict=True))
            if (rem > 0.0 and dy < slope[1] * dx - 1e-9) or (rem < 0.0 and dy > slope[0] * dx + 1e-9)
        ]
        if not free:
            break
        span = sum(dxs[i] for i in free)
        for i in free:
            dys[i] = max(slope[0] * dxs[i], min(slope[1] * dxs[i], dys[i] + rem * (dxs[i] / span)))
    out_y = [0.0]
    for dy in dys:
        out_y.append(out_y[-1] + dy)
    return np.asarray(xs, dtype=np.float64), np.asarray(out_y, dtype=np.float64)


def local_tone(
    L: FloatPlane,
    shadows: float,
    highlights: float,
    *,
    pin_blacks: bool = False,
    shadow_gain: float = SHADOW_GAIN,
    highlight_gain: float = HIGHLIGHT_GAIN,
) -> FloatPlane:
    """Lightroom-like local Shadows/Highlights on `L` (0..100).

    With `pin_blacks=True`, the shadow lift vanishes at `L = 0` and peaks in deep shadows (`L = 15..35`), opening
    shadow detail while keeping true blacks ink-deep instead of milky grey."""
    if abs(shadows) < 1.0 and abs(highlights) < 1.0:
        return L
    base = guided_base(L)
    t = np.minimum(np.maximum(base / 100.0, 0.0), 1.0)
    if pin_blacks:
        s_bell = (t**1.6) * ((1.0 - t) ** 2.8)
        s_max = float(np.max(s_bell))
        s_w = s_bell / s_max if s_max > 1e-6 else s_bell
        h_bell = (t**2.2) * ((1.0 - t) ** 0.3)
        h_max = float(np.max(h_bell))
        h_w = h_bell / h_max if h_max > 1e-6 else h_bell
        s_amp = 20.0 * (shadow_gain / SHADOW_GAIN)
        h_amp = 20.0 * (highlight_gain / HIGHLIGHT_GAIN)
        lift = s_amp * (shadows / 100.0) * s_w + h_amp * (highlights / 100.0) * h_w
    else:
        lift = shadow_gain * (shadows / 100.0) * ((1.0 - t) ** 2) + highlight_gain * (highlights / 100.0) * (t**2)
    return _f32(np.minimum(np.maximum(L + lift, 0.0), 100.0))


def anchor_black_white(L: FloatPlane, *, black_target: float = 0.5, white_lift: float = 1.5) -> FloatPlane:
    """Pull faded blacks gently toward true black without crushing shadow detail or clipping highlights."""
    flat = L.ravel().copy()
    flat.sort()
    n = int(flat.size)
    if n == 0:
        return L
    p1 = float(flat[min(n - 1, int(0.01 * (n - 1)))])
    p99 = float(flat[min(n - 1, int(0.995 * (n - 1)))])
    if p99 - p1 < 10.0:
        return L
    lo = max(0.0, p1 - black_target)
    hi = min(100.0, p99 + white_lift)
    out = (L - lo) * (hi / max(10.0, p99 - lo))
    return _f32(np.minimum(np.maximum(out, 0.0), 100.0))


def clarity(L: FloatPlane, amount: float, *, gain: float = CLARITY_GAIN) -> FloatPlane:
    """Mid-scale local contrast in the midtones (`amount` in -100..100)."""
    if abs(amount) < 1.0:
        return L
    sigma = max(2.0, 0.015 * max(int(L.shape[0]), int(L.shape[1])))
    detail = L - _f32(cv2.GaussianBlur(L, (0, 0), sigma))
    mid = np.minimum(np.maximum(1.0 - ((L - 50.0) / 50.0) ** 2, 0.0), 1.0)
    return _f32(np.minimum(np.maximum(L + gain * (amount / 100.0) * mid * detail, 0.0), 100.0))


def vignette(L: FloatPlane, amount: float, *, gain: float = VIGNETTE_GAIN) -> FloatPlane:
    """Radial corner darkening/lightening (`amount` in -100..100; negative darkens corners)."""
    if abs(amount) < 1.0:
        return L
    h, w = int(L.shape[0]), int(L.shape[1])
    if h == 0 or w == 0:
        return L
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (
        ((xx.astype(np.float32) - w / 2.0) / (w / 2.0)) ** 2 + ((yy.astype(np.float32) - h / 2.0) / (h / 2.0)) ** 2
    ) / 2.0
    return _f32(L * (1.0 + gain * (amount / 100.0) * r2))


def skin_rotation(
    L: FloatPlane,
    a: FloatPlane,
    b: FloatPlane,
    *,
    skin_hue: float = SKIN_HUE,
    skin_turn: float = SKIN_TURN,
) -> float:
    """One-sided CIELAB hue rotation (degrees) guarding skin-like pixels against reddish casts."""
    h_deg = np.degrees(np.arctan2(b, a))
    chroma = np.hypot(a, b)
    mask = (h_deg > 25.0) & (h_deg < 75.0) & (chroma > 12.0) & (chroma < 45.0) & (L > 25.0) & (L < 90.0)
    if float(mask.mean()) < 0.03:
        return 0.0
    deg = 0.6 * (skin_hue - float(np.median(h_deg[mask])))
    return max(0.0, min(skin_turn, deg))


def apply_skin_guard(L: FloatPlane, a: FloatPlane, b: FloatPlane) -> tuple[FloatPlane, FloatPlane]:
    """Rotate `(a, b)` by `skin_rotation` when skin pixels lean too red."""
    deg = skin_rotation(L, a, b)
    if deg < 0.1:
        return a, b
    rad = float(np.deg2rad(deg))
    c, s = float(np.cos(rad)), float(np.sin(rad))
    return _f32(a * c - b * s), _f32(a * s + b * c)


def apply_vibrance(a: FloatPlane, b: FloatPlane, amount: float, *, knee: float = 40.0) -> tuple[FloatPlane, FloatPlane]:
    """Gentle chroma lift strongest on muted tones and tapered on already-saturated colours (`amount` in -100..100)."""
    if abs(amount) < 1.0:
        return a, b
    chroma = np.hypot(a, b)
    scale = 1.0 + (amount / 100.0) * (1.0 / (1.0 + (chroma / knee) ** 2))
    return _f32(a * scale), _f32(b * scale)


_LUT_CACHE: dict[tuple[str, int], NDArray[np.float32]] = {}


def _build_lut(look_name: str, size: int = 17) -> NDArray[np.float32]:
    key = (look_name, size)
    cached = _LUT_CACHE.get(key)
    if cached is not None:
        return cached
    fn = film_looks.LOOKS[look_name]
    grid = np.linspace(0.0, 1.0, size, dtype=np.float32)
    lut = np.empty((size, size, size, 3), dtype=np.float32)
    for ir, r in enumerate(grid):
        for ig, g in enumerate(grid):
            for ib, b in enumerate(grid):
                lut[ir, ig, ib] = fn((float(r), float(g), float(b)))
    _LUT_CACHE[key] = lut
    return lut


def apply_film_look(bgr: Image, look_name: str, strength: float = 0.25, *, lut_size: int = 17) -> Image:
    """Apply a `strata_python.film_looks` analytic OKLab look to a BGR uint8 image via trilinear 3D LUT lookup."""
    if strength <= 0.005 or look_name not in film_looks.LOOKS:
        return bgr
    lut = _build_lut(look_name, lut_size)
    rgb = _f32(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) / 255.0
    scaled = np.minimum(np.maximum(rgb, 0.0), 1.0) * (lut_size - 1)
    i0 = np.floor(scaled).astype(np.int32)
    i1 = np.minimum(i0 + 1, lut_size - 1)
    frac = scaled - i0
    r0, g0, b0 = i0[..., 0], i0[..., 1], i0[..., 2]
    r1, g1, b1 = i1[..., 0], i1[..., 1], i1[..., 2]
    fr, fg, fb = frac[..., 0:1], frac[..., 1:2], frac[..., 2:3]
    c00 = lut[r0, g0, b0] * (1.0 - fb) + lut[r0, g0, b1] * fb
    c01 = lut[r0, g1, b0] * (1.0 - fb) + lut[r0, g1, b1] * fb
    c10 = lut[r1, g0, b0] * (1.0 - fb) + lut[r1, g0, b1] * fb
    c11 = lut[r1, g1, b0] * (1.0 - fb) + lut[r1, g1, b1] * fb
    c0 = c00 * (1.0 - fg) + c01 * fg
    c1 = c10 * (1.0 - fg) + c11 * fg
    out_rgb = c0 * (1.0 - fr) + c1 * fr
    s = max(0.0, min(1.0, float(strength)))
    blended = rgb * (1.0 - s) + out_rgb * s
    u8_rgb = np.minimum(np.maximum(np.rint(blended * 255.0), 0.0), 255.0).astype(np.uint8)
    return _u8(cv2.cvtColor(u8_rgb, cv2.COLOR_RGB2BGR))


def apply_tone(bgr: Image, params: ToneParams) -> Image:
    """Apply partial white balance, black-pinned tonal shaping, clarity, vibrance, skin guard, and optional film look."""
    if bgr.ndim != 3:
        return bgr
    g_rgb = [1.0 + params.wb_amount * (g - 1.0) for g in params.wb_gain_rgb]
    g_bgr = np.asarray(g_rgb[::-1], dtype=np.float32)
    wb = np.minimum(np.maximum(bgr.astype(np.float32) * g_bgr[None, None, :], 0.0), 255.0).astype(np.uint8)

    lab = _f32(cv2.cvtColor(wb.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    luma, a, b = _f32(lab[..., 0]), _f32(lab[..., 1]), _f32(lab[..., 2])
    if params.anchor_blacks:
        luma = anchor_black_white(luma, black_target=params.black_target, white_lift=params.white_lift)
    luma_before = luma
    luma = local_tone(luma, params.shadows, params.highlights, pin_blacks=params.pin_blacks)
    if params.pin_blacks:
        delta_pos = np.maximum(luma - luma_before, 0.0)
        c_comp = np.minimum(np.maximum(1.0 + 0.55 * (delta_pos / np.maximum(luma_before, 18.0)), 1.0), 1.28)
        a = _f32(a * c_comp)
        b = _f32(b * c_comp)
    luma = clarity(luma, params.clarity)
    a, b = apply_vibrance(a, b, params.vibrance)
    if params.skin_guard:
        a, b = apply_skin_guard(luma, a, b)

    merged_lab = np.empty_like(lab)
    merged_lab[..., 0] = luma
    merged_lab[..., 1] = a
    merged_lab[..., 2] = b
    out_f = _f32(cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)) * 255.0
    out = np.minimum(np.maximum(np.rint(out_f), 0.0), 255.0).astype(np.uint8)
    if params.film_look and params.look_strength > 0.0:
        out = apply_film_look(out, params.film_look, params.look_strength)
    return out


def plan_photo_enhance(
    context: Mapping[str, Any] | None = None,
    *,
    wb_gain_rgb: Sequence[float] = (1.0, 1.0, 1.0),
) -> EnhancePlan:
    """Map `photo-context-v1` classification + `colour-estimate` white-balance gain into a period-faithful `EnhancePlan`.

    Handwritten photograph backs (`side == 'back'` or `medium == 'handwritten_back'`) are skipped so archival paper
    and handwriting stay untouched."""
    ctx = dict(context or {})
    side = str(ctx.get("side") or "front").lower()
    medium = str(ctx.get("medium") or "colour_print").lower()
    if side == "back" or medium == "handwritten_back":
        return EnhancePlan(skip=True, reason="photograph back: keep faithful archival scan", tone=ToneParams())

    lighting = str(ctx.get("lighting") or "daylight_sun").lower()
    issues = {str(x).lower() for x in (ctx.get("issues") or ())}
    gain_t = (float(wb_gain_rgb[0]), float(wb_gain_rgb[1]), float(wb_gain_rgb[2]))

    if medium == "bw_print":
        return EnhancePlan(
            skip=False,
            reason="b&w print: anchor blacks and lift local shadows",
            tone=ToneParams(
                wb_gain_rgb=gain_t,
                wb_amount=0.85,
                shadows=45.0 if "crushed_shadows" in issues else 30.0,
                highlights=-25.0,
                clarity=16.0,
                vibrance=0.0,
                skin_guard=False,
            ),
        )

    wb_amount = 0.60 if ("yellow_cast" in issues or "magenta_cast" in issues) else 0.45
    shadows = 44.0 if ("crushed_shadows" in issues or lighting in ("daylight_sun", "low_light")) else 34.0
    highlights = -34.0 if ("blown_highlights" in issues or lighting in ("indoor_flash", "daylight_sun")) else -24.0
    look = "family_film_reversal" if medium == "slide_reversal" else "family_film_cinema"
    return EnhancePlan(
        skip=False,
        reason=f"{medium} ({lighting}): ink-deep black-pinned shadow lift, chroma-preserved, highlight recovery, partial WB",
        tone=ToneParams(
            wb_gain_rgb=gain_t,
            wb_amount=wb_amount,
            anchor_blacks=True,
            black_target=0.0,
            white_lift=1.2,
            shadows=shadows,
            highlights=highlights,
            pin_blacks=True,
            clarity=16.0,
            vibrance=20.0,
            skin_guard=True,
            film_look=look,
            look_strength=0.22,
        ),
    )


def frequency_blend_detail(
    base_bgr: Image,
    detail_bgr: Image,
    *,
    mid_alpha: float = 0.30,
    sharp_alpha: float | None = None,
    grain_keep: float = 0.80,
    align_flow: bool = True,
    low_sigma: float = 14.0,
    sharp_sigma: float = 6.0,
    grain_sigma: float = 1.4,
) -> Image:
    """Edge-gated hybrid frequency-separated detail blend of an AI-enhanced image (`detail_bgr`) onto a real scan (`base_bgr`).

    Keeps 100% of low-frequency colour/tone and `grain_keep` of real scanned film grain from `base_bgr` while transferring
    edge-gated tight sharpness (`grain_sigma..sharp_sigma`, clamped ±8 L) at `sharp_alpha` (defaults to `0.75`, or `0.0`
    when `mid_alpha == 0.0`) and gentle mid-band structure (`sharp_sigma..low_sigma`, clamped ±5 L) at `mid_alpha`, keeping
    smooth skin and flat areas untouched."""
    eff_sharp = (0.0 if mid_alpha <= 0.005 else 0.75) if sharp_alpha is None else sharp_alpha
    if (mid_alpha <= 0.005 and eff_sharp <= 0.005) or base_bgr.ndim != 3:
        return base_bgr
    h, w = int(base_bgr.shape[0]), int(base_bgr.shape[1])
    ai_rs = _u8(cv2.resize(detail_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4))
    if align_flow and min(h, w) >= 64:
        max_mag = max(25.0, float(max(h, w)) * 0.015)
        map_x, map_y = scan.compute_dis_flow_maps(base_bgr, ai_rs, max_dim=1200.0, max_mag=max_mag)
        ai_rs = _u8(
            cv2.remap(
                ai_rs,
                map_x,
                map_y,
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )

    lab_b = _f32(cv2.cvtColor(base_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    lab_a = _f32(cv2.cvtColor(ai_rs.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    Lb, La = _f32(lab_b[..., 0]), _f32(lab_a[..., 0])

    b_low = _f32(cv2.GaussianBlur(Lb, (0, 0), low_sigma))
    b_mid_cut = _f32(cv2.GaussianBlur(Lb, (0, 0), sharp_sigma))
    b_fine = _f32(cv2.GaussianBlur(Lb, (0, 0), grain_sigma))
    b_grain = Lb - b_fine
    b_sharp = b_fine - b_mid_cut
    b_mid = b_mid_cut - b_low

    a_low = _f32(cv2.GaussianBlur(La, (0, 0), low_sigma))
    a_mid_cut = _f32(cv2.GaussianBlur(La, (0, 0), sharp_sigma))
    a_fine = _f32(cv2.GaussianBlur(La, (0, 0), grain_sigma))
    a_grain = La - a_fine
    a_sharp = a_fine - a_mid_cut
    a_mid = a_mid_cut - a_low

    gx = _f32(cv2.Sobel(b_fine, cv2.CV_32F, 1, 0, ksize=3))
    gy = _f32(cv2.Sobel(b_fine, cv2.CV_32F, 0, 1, ksize=3))
    grad = _f32(cv2.GaussianBlur(_f32(np.hypot(gx, gy)), (0, 0), 2.5))
    gate = _f32(np.minimum(np.maximum((grad - 3.0) / 9.0, 0.0), 1.0))

    d_sharp = _f32(np.minimum(np.maximum(a_sharp - b_sharp, -8.0), 8.0))
    d_mid = _f32(np.minimum(np.maximum(a_mid - b_mid, -5.0), 5.0))
    ma = max(0.0, min(1.0, float(mid_alpha)))
    sa = max(0.0, min(1.0, float(eff_sharp)))
    gk = max(0.0, min(1.0, float(grain_keep)))
    grain_mix = _f32((1.0 - gk) * gate)
    l_out = _f32(
        np.minimum(
            np.maximum(
                b_low
                + b_mid
                + ma * gate * d_mid
                + b_sharp
                + sa * gate * d_sharp
                + (1.0 - grain_mix) * b_grain
                + grain_mix * a_grain,
                0.0,
            ),
            100.0,
        )
    )
    out_lab = lab_b.copy()
    out_lab[..., 0] = l_out
    out_f = _f32(cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)) * 255.0
    return np.minimum(np.maximum(np.rint(out_f), 0.0), 255.0).astype(np.uint8)


def upscale_base_if_small(
    bgr: Image,
    *,
    target_long_side: int = 3840,
    min_ratio: float = 1.6,
) -> tuple[Image, float]:
    """Upscale a low-resolution photo base toward `target_long_side` (default 4K) with `INTER_LANCZOS4` to preserve grain.

    Only upscales when `target_long_side / max(h, w) > min_ratio` so already high-resolution scans (e.g. 600 DPI prints
    at 2400-3600 px) stay untouched at native resolution (`scale_ratio == 1.0`).
    """
    if bgr.ndim < 2:
        return bgr, 1.0
    h, w = int(bgr.shape[0]), int(bgr.shape[1])
    long_side = max(h, w)
    if long_side <= 0 or target_long_side <= 0:
        return bgr, 1.0
    ratio = float(target_long_side) / float(long_side)
    if ratio <= max(1.0, float(min_ratio)):
        return bgr, 1.0
    tw = max(1, round(w * ratio))
    th = max(1, round(h * ratio))
    return _u8(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_LANCZOS4)), float(max(tw, th)) / float(long_side)


def estimate_flat_grain(bgr: Image, *, grain_sigma: float = 1.4) -> float:
    """Estimate fine-scale film grain sigma (in CIE L* units) using robust MAD on low-gradient midtone regions."""
    if bgr.ndim != 3:
        return 0.0
    lab = _f32(cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    L = _f32(lab[..., 0])
    fine = _f32(cv2.GaussianBlur(L, (0, 0), grain_sigma))
    g = L - fine
    gx = _f32(cv2.Sobel(fine, cv2.CV_32F, 1, 0, ksize=3))
    gy = _f32(cv2.Sobel(fine, cv2.CV_32F, 0, 1, ksize=3))
    grad = _f32(np.hypot(gx, gy))
    mask = (grad < 4.0) & (fine > 10.0) & (fine < 92.0)
    vals = g[mask] if int(mask.sum()) > 100 else g.ravel()
    med = float(np.median(vals))
    return float(1.4826 * np.median(np.abs(vals - med)))


def restore_upscale_grain(
    bgr: Image,
    upscale_ratio: float,
    *,
    max_target_sigma: float = 1.4,
    grain_sigma: float = 1.4,
    cloud_sigma: float = 0.7,
    seed: int | None = None,
) -> Image:
    """Restore luminance-weighted organic film grain proportionally to `upscale_ratio` so upscaled low-res photos match
    the natural print texture of native high-DPI scans while leaving un-upscaled scans (`upscale_ratio <= 1.1`) untouched.

    Measures the image's own flat-area grain (`estimate_flat_grain`) and adds only the quadratic deficit up to
    `target = max_target_sigma * clamp((upscale_ratio - 1.0) / 1.2, 0, 1)`.
    """
    if upscale_ratio <= 1.1 or max_target_sigma <= 0.0 or bgr.ndim != 3:
        return bgr
    ramp = max(0.0, min(1.0, (float(upscale_ratio) - 1.0) / 1.2))
    target = float(max_target_sigma) * ramp
    cur = estimate_flat_grain(bgr, grain_sigma=grain_sigma)
    if cur >= target:
        return bgr
    deficit = float(math.sqrt(max(0.0, target * target - cur * cur)))
    if deficit <= 0.05:
        return bgr

    lab = _f32(cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    L = _f32(lab[..., 0])
    fine = _f32(cv2.GaussianBlur(L, (0, 0), grain_sigma))
    h, w = int(L.shape[0]), int(L.shape[1])
    eff_seed = (
        seed if seed is not None else ((h * 73856093) ^ (w * 19349663) ^ round(float(L.mean()) * 1000)) & 0xFFFFFFFF
    )
    rng = np.random.default_rng(eff_seed)
    raw_n = rng.standard_normal((h, w), dtype=np.float32)
    org = _f32(cv2.GaussianBlur(raw_n, (0, 0), cloud_sigma))
    org_std = float(np.std(org))
    if org_std > 1e-6:
        org = org / org_std
    t = _f32(np.minimum(np.maximum(fine / 100.0, 0.0), 1.0))
    weight = _f32(np.minimum(np.maximum(4.0 * t * (1.0 - t), 0.15), 1.0))
    w_rms = float(math.sqrt(float(np.mean(weight * weight))))
    if w_rms > 1e-6:
        weight = weight / w_rms

    lab[..., 0] = _f32(np.minimum(np.maximum(L + deficit * weight * org, 0.0), 100.0))
    out_f = _f32(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)) * 255.0
    return np.minimum(np.maximum(np.rint(out_f), 0.0), 255.0).astype(np.uint8)
