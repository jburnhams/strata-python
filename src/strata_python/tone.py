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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from strata_python import film_looks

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
    for _ in range(3):
        out_y = [0.0]
        for i in range(len(xs) - 1):
            dx = xs[i + 1] - xs[i]
            dy = max(slope[0] * dx, min(slope[1] * dx, ys[i + 1] - ys[i]))
            out_y.append(out_y[-1] + dy)
        if out_y[-1] > 100.0:
            scale = 100.0 / max(out_y[-1], 1e-6)
            out_y = [v * scale for v in out_y]
        ys = out_y
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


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
        s_bell = (t**0.7) * ((1.0 - t) ** 2.5)
        s_max = float(np.max(s_bell))
        s_w = s_bell / s_max if s_max > 1e-6 else s_bell
        h_bell = (t**2.0) * ((1.0 - t) ** 0.3)
        h_max = float(np.max(h_bell))
        h_w = h_bell / h_max if h_max > 1e-6 else h_bell
        lift = 22.0 * (shadows / 100.0) * s_w + 22.0 * (highlights / 100.0) * h_w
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
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = (
        ((xx.astype(np.float32) - w / 2.0) / max(1.0, w / 2.0)) ** 2
        + ((yy.astype(np.float32) - h / 2.0) / max(1.0, h / 2.0)) ** 2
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
    luma = local_tone(luma, params.shadows, params.highlights, pin_blacks=params.pin_blacks)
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
    shadows = 55.0 if ("crushed_shadows" in issues or lighting in ("daylight_sun", "low_light")) else 38.0
    highlights = -35.0 if ("blown_highlights" in issues or lighting in ("indoor_flash", "daylight_sun")) else -22.0
    look = "family_film_reversal" if medium == "slide_reversal" else "family_film_cinema"
    return EnhancePlan(
        skip=False,
        reason=f"{medium} ({lighting}): black-pinned shadow lift, highlight recovery, partial WB",
        tone=ToneParams(
            wb_gain_rgb=gain_t,
            wb_amount=wb_amount,
            anchor_blacks=True,
            black_target=0.5,
            white_lift=1.5,
            shadows=shadows,
            highlights=highlights,
            pin_blacks=True,
            clarity=14.0,
            vibrance=10.0,
            skin_guard=True,
            film_look=look,
            look_strength=0.15,
        ),
    )


def frequency_blend_detail(
    base_bgr: Image,
    detail_bgr: Image,
    *,
    mid_alpha: float = 0.35,
    grain_keep: float = 0.90,
    align_flow: bool = True,
    low_sigma: float = 10.0,
    grain_sigma: float = 1.8,
) -> Image:
    """Frequency-separated detail blend of an AI-enhanced image (`detail_bgr`) onto a real scan (`base_bgr`).

    Keeps 100% of low-frequency colour/tone and `grain_keep` of real scanned film grain from `base_bgr` while nudging
    mid-frequency structural detail (`grain_sigma..low_sigma`) by `mid_alpha` toward DIS-aligned `detail_bgr`."""
    if mid_alpha <= 0.005 or base_bgr.ndim != 3:
        return base_bgr
    h, w = int(base_bgr.shape[0]), int(base_bgr.shape[1])
    ai_rs = _u8(cv2.resize(detail_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4))
    if align_flow and min(h, w) >= 64:
        s = min(0.5, 1200.0 / max(h, w))
        fa = _u8(
            cv2.cvtColor(_u8(cv2.resize(base_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)), cv2.COLOR_BGR2GRAY)
        )
        fb = _u8(
            cv2.cvtColor(_u8(cv2.resize(ai_rs, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)), cv2.COLOR_BGR2GRAY)
        )
        dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow_buf = np.zeros((fa.shape[0], fa.shape[1], 2), dtype=np.float32)
        flow_s = _f32(cv2.GaussianBlur(_f32(dis.calc(fa, fb, flow_buf)), (15, 15), 0))
        flow = _f32(cv2.resize(flow_s, (w, h), interpolation=cv2.INTER_LINEAR)) / s
        yy, xx = np.mgrid[0:h, 0:w]
        ai_rs = _u8(
            cv2.remap(
                ai_rs,
                xx.astype(np.float32) + flow[..., 0],
                yy.astype(np.float32) + flow[..., 1],
                interpolation=cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REPLICATE,
            )
        )

    lab_b = _f32(cv2.cvtColor(base_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    lab_a = _f32(cv2.cvtColor(ai_rs.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB))
    Lb, La = _f32(lab_b[..., 0]), _f32(lab_a[..., 0])

    b_low = _f32(cv2.GaussianBlur(Lb, (0, 0), low_sigma))
    b_mid_low = _f32(cv2.GaussianBlur(Lb, (0, 0), grain_sigma))
    b_grain = Lb - b_mid_low
    b_mid = b_mid_low - b_low

    a_low = _f32(cv2.GaussianBlur(La, (0, 0), low_sigma))
    a_mid_low = _f32(cv2.GaussianBlur(La, (0, 0), grain_sigma))
    a_grain = La - a_mid_low
    a_mid = a_mid_low - a_low

    ma = max(0.0, min(1.0, float(mid_alpha)))
    gk = max(0.0, min(1.0, float(grain_keep)))
    l_out = _f32(
        np.minimum(
            np.maximum(b_low + (1.0 - ma) * b_mid + ma * a_mid + gk * b_grain + (1.0 - gk) * a_grain, 0.0),
            100.0,
        )
    )
    out_lab = lab_b.copy()
    out_lab[..., 0] = l_out
    out_f = _f32(cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)) * 255.0
    return np.minimum(np.maximum(np.rint(out_f), 0.0), 255.0).astype(np.uint8)
