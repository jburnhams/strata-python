"""Scanner streak detection and repair, scanned-photo cropping, rotated-pass pairing, and artifact-masked merging.

Needs `strata-python[vision]` (`opencv-python-headless` and `numpy`). Shared by `strata-scan` (both document streak
repair and dual-pass scanned photos) and any app that aligns and merges multiple captures of a flat print or still.

A duplex or sheet-fed scanner has two recurring artefacts:
1. Exact-vertical streaks from stuck CIS sensor pixels (bright) or dust on the glass (mid-grey, darker on light regions
   and lighter on dark regions). Must be detected on the raw unrotated scan strip before rotation, ignoring any
   pure-white ADF padding at the bottom of the page.
2. Stray dust, hairs, lint and anisotropic feed stretch (~0.5% along the travel axis). Scanning each photograph twice
   at 90° puts the two passes' vertical streaks perpendicular to each other so they intersect only at tiny points, and
   lets sub-pixel affine registration (`SIFT` + `RANSAC` + `ECC`) merge clean pixels from both passes while masking out
   single-pass streaks and dust outliers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]
Streak = tuple[int, int]
CropBox = tuple[int, int, int, int]

STREAK_RAD = 10  # half-width (px) of the horizontal median baseline used to spot vertical sensor streaks
STREAK_DIFF = 7.0  # minimum column-mean deviation (0-255) over the local horizontal median
STREAK_BRIGHT_DIFF = 12.0  # stricter column-mean excess for bright-only stuck-pixel mode
STREAK_SHOULDER = 3.0  # adjacent 1 px demosaic/compression bleed included in a detected streak
STREAK_PERSIST = 0.70  # share of non-black active rows where a streak must deviate from its neighbours
STREAK_MAX_WIDTH = 8  # stuck sensor pixels plus bleed stay narrow; wider bands are margins or image features
STEP_EDGE_MAX = 15.0  # |median(left - right)| above this is a real step edge (paper/photo edge on bed), not a streak


@dataclass(frozen=True)
class PhotoCrop:
    """A photograph cropped from a full scanner page, with its pre-rotation vertical streak mask aligned to the crop."""

    image: Image
    streak_mask: Image
    box: CropBox
    streaks: tuple[Streak, ...]


@dataclass(frozen=True)
class ScanPair:
    """One logical photograph from a folder of scans: either a paired rotated duplicate or an unpaired single scan."""

    primary: int
    secondary: int | None
    inliers: int
    affine: NDArray[np.float64] | None


@dataclass(frozen=True)
class MergeResult:
    """The result of aligning and merging two rotated scans of the same photograph."""

    image: Image
    inpainted_pixels: int
    outlier_pixels_a: int
    outlier_pixels_b: int
    ecc_correlation: float | None
    aligned: bool = True


def _u8(arr: object) -> Image:
    return np.asarray(arr, dtype=np.uint8)


def _f32(arr: Any) -> NDArray[np.float32]:
    return np.asarray(arr, dtype=np.float32)


def _argbest(values: Sequence[float]) -> int:
    return max(range(len(values)), key=values.__getitem__)


def _gray(img: Image) -> Image:
    return img if img.ndim == 2 else _u8(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))


def active_scan_rows(img: Image, *, white_threshold: int = 252, min_non_white_frac: float = 0.02) -> int:
    """Height `y_end` of the active scanned strip above pure-white ADF bottom padding.

    Requires at least `min_non_white_frac` of columns in a row to be non-white so a narrow scanner streak extending
    into the white padding cannot defeat trimming."""
    h = int(img.shape[0])
    if h == 0:
        return 0
    non_white = (img.min(axis=2) < white_threshold) if img.ndim == 3 else (img < white_threshold)
    nz = np.nonzero(non_white.mean(axis=1) >= min_non_white_frac)[0]
    return int(nz[-1]) + 1 if nz.size > 0 else h


def _column_deviation(sub: Image, rad: int, *, bright_only: bool) -> NDArray[np.float32]:
    """Per-column deviation from local horizontal median, aggregated over horizontal bands so mid-grey streaks whose
    positive and negative row deltas cancel in a full-column mean are still detected."""
    h, w = int(sub.shape[0]), int(sub.shape[1])
    n_bands = min(8, max(1, h // 4))
    acc = np.zeros(w, dtype=np.float32)
    for b in range(n_bands):
        y0 = (b * h) // n_bands
        y1 = ((b + 1) * h) // n_bands
        raw_mean = np.asarray(sub[y0:y1].mean(axis=0, dtype=np.float32), dtype=np.float32)
        col_mean = raw_mean if raw_mean.ndim == 2 else raw_mean.reshape(w, 1)
        c = int(col_mean.shape[1])
        pad = np.empty((w + 2 * rad, c), dtype=np.float32)
        pad[:rad] = col_mean[0]
        pad[rad : rad + w] = col_mean
        pad[rad + w :] = col_mean[-1]
        win = np.empty((2 * rad + 1, w, c), dtype=np.float32)
        for i in range(2 * rad + 1):
            win[i] = pad[i : i + w]
        base = np.asarray(np.median(win, axis=0), dtype=np.float32)
        delta = col_mean - base
        if bright_only:
            acc += np.asarray(delta.max(axis=1), dtype=np.float32)
        else:
            acc += np.asarray(np.abs(delta).max(axis=1), dtype=np.float32)
    return acc / float(n_bands)


def find_streaks(
    img: Image,
    *,
    rad: int = STREAK_RAD,
    diff: float | None = None,
    max_width: int = STREAK_MAX_WIDTH,
    bright_only: bool = False,
) -> list[Streak]:
    """Exact-vertical scanner streaks (stuck pixels and glass dust) as inclusive `(x0, x1)` column spans.

    Must run on the raw scan before any rotation. Automatically trims pure-white ADF bottom padding before measuring
    persistence across the top and bottom halves of the active scanned strip."""
    y_end = active_scan_rows(img)
    sub = img[:y_end]
    h, w = int(sub.shape[0]), int(sub.shape[1])
    if w < 2 * rad + 5 or h < 20:
        return []
    thresh = (STREAK_BRIGHT_DIFF if bright_only else STREAK_DIFF) if diff is None else diff
    shoulder = 3.0 if bright_only else STREAK_SHOULDER
    col_diff = _column_deviation(sub, rad, bright_only=bright_only)
    xs = np.nonzero(col_diff >= thresh)[0]
    if xs.size == 0:
        return []

    runs: list[Streak] = []
    start = prev = int(xs[0])
    for x in xs[1:]:
        xi = int(x)
        if xi == prev + 1:
            prev = xi
        else:
            runs.append((start, prev))
            start = prev = xi
    runs.append((start, prev))

    streaks: list[Streak] = []
    half = h // 2
    row_thresh = 8.0 if bright_only else 6.0
    persist = STREAK_PERSIST
    for x0, x1 in runs:
        if x1 - x0 + 1 > max_width or x0 < 4 or x1 > w - 5:
            continue
        while x0 > 4 and x1 - x0 + 1 < max_width and float(col_diff[x0 - 1]) >= shoulder:
            x0 -= 1
        while x1 < w - 5 and x1 - x0 + 1 < max_width and float(col_diff[x1 + 1]) >= shoulder:
            x1 += 1
        peak_x = x0 + _argbest([float(v) for v in col_diff[x0 : x1 + 1]])
        left_col = sub[:, x0 - 1].astype(np.float32).reshape(h, -1)
        right_col = sub[:, x1 + 1].astype(np.float32).reshape(h, -1)
        peak_col = sub[:, peak_x].astype(np.float32).reshape(h, -1)
        # Skip step edges (photo or paper edge against a dark/grey scanner bed): left and right must not have a
        # systematic signed brightness jump (unlike film grain, whose signed difference cancels out around zero).
        if float(np.abs(np.median(left_col - right_col, axis=0)).max()) > STEP_EDGE_MAX:
            continue
        nb = 0.5 * (left_col + right_col)
        non_black = nb.max(axis=1) >= 20.0
        top_nb, bot_nb = non_black[:half], non_black[half:]
        if int(top_nb.sum()) < 10 or int(bot_nb.sum()) < 10:
            continue
        delta = peak_col - nb
        hit = (delta.max(axis=1) > row_thresh) if bright_only else (np.abs(delta).max(axis=1) > row_thresh)
        all_frac = float(hit[non_black].mean())
        top_frac = float(hit[:half][top_nb].mean())
        bot_frac = float(hit[half:][bot_nb].mean())
        if all_frac >= persist and top_frac >= persist - 0.1 and bot_frac >= persist - 0.1:
            streaks.append((x0, x1))
    return streaks


def streak_mask(
    img: Image,
    streaks: Sequence[Streak] | None = None,
    *,
    pad: int = 2,
    strong_pad: int = 4,
    strong_diff: float = 20.0,
) -> Image:
    """2D uint8 mask (`255` on detected vertical streak columns, `0` elsewhere) for masking before a multi-pass merge."""
    h, w = int(img.shape[0]), int(img.shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)
    found = list(find_streaks(img) if streaks is None else streaks)
    if not found or h == 0 or w == 0:
        return mask
    y_end = active_scan_rows(img)
    col_diff = (
        _column_deviation(img[:y_end], STREAK_RAD, bright_only=False)
        if y_end >= 20 and w >= 2 * STREAK_RAD + 5
        else None
    )
    for x0, x1 in found:
        peak = float(np.max(col_diff[x0 : x1 + 1])) if col_diff is not None and x1 < w else 0.0
        extra = strong_pad if peak >= strong_diff else pad
        mask[:, max(0, x0 - extra) : min(w, x1 + extra + 1)] = 255
    return mask


def remove_streaks(img: Image, streaks: Sequence[Streak] | None = None) -> Image:
    """Repair vertical streaks on a single scan by linearly interpolating each row from adjacent non-stuck columns."""
    found = list(find_streaks(img) if streaks is None else streaks)
    if not found:
        return img
    out = img.copy()
    w = int(out.shape[1])
    for x0, x1 in found:
        if x0 < 1 or x1 >= w - 1:
            continue
        n = x1 - x0 + 1
        left = out[:, x0 - 1].astype(np.float32)
        right = out[:, x1 + 1].astype(np.float32)
        for i in range(n):
            t = (i + 1) / (n + 1)
            out[:, x0 + i] = np.rint((1.0 - t) * left + t * right).astype(np.uint8)
    return out


def _trim_shadow_edges(crop: Image, bg_bgr: NDArray[np.float32], max_trim: int = 80) -> CropBox:
    """Trim uniform grey scanner-bed shadow strips along the outer edges of a cropped photograph."""
    h, w = int(crop.shape[0]), int(crop.shape[1])
    if h < 20 or w < 20 or crop.ndim != 3:
        return (0, 0, w, h)

    def is_shadow_line(line: NDArray[np.float32]) -> bool:
        med = np.asarray(np.median(line, axis=0), dtype=np.float32)
        mad = float(np.median(np.abs(line - med)))
        dist_bg = float(np.sqrt(np.sum((med - bg_bgr) ** 2)))
        chroma = float(np.max(med) - np.min(med))
        return mad < 6.0 and chroma < 24.0 and dist_bg < 55.0 and float(np.mean(med)) < float(np.mean(bg_bgr))

    cf = crop.astype(np.float32)
    max_x = min(max_trim, w // 10)
    max_y = min(max_trim, h // 10)
    left = 0
    while left < max_x and is_shadow_line(cf[:, left]):
        left += 1
    right = w
    while right > w - max_x and is_shadow_line(cf[:, right - 1]):
        right -= 1
    top = 0
    while top < max_y and is_shadow_line(cf[top, :]):
        top += 1
    bottom = h
    while bottom > h - max_y and is_shadow_line(cf[bottom - 1, :]):
        bottom -= 1
    return (left, top, max(1, right - left), max(1, bottom - top))


def crop_scanned_photo(img: Image, *, pad_inset: int = 3) -> PhotoCrop:
    """Crop a photograph (front or back) from a full scanner page, returning the crop and its pre-rotation streak mask.

    Handles both bright/dark photo fronts and off-white handwritten backs on grey or dark scanner beds, trimming
    pure-white ADF bottom padding, linear scanner-lamp falloff across the bed, and residual edge shadows."""
    y_end = active_scan_rows(img)
    sub = img[:y_end]
    streaks = tuple(find_streaks(sub))
    smask = streak_mask(sub, streaks)
    h, w = int(sub.shape[0]), int(sub.shape[1])
    if h < 40 or w < 40:
        return PhotoCrop(sub.copy(), smask, (0, 0, w, h), streaks)

    bgr = sub if sub.ndim == 3 else _u8(cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR))
    strip_w = max(16, int(w * 0.03))
    strip_l = bgr[:, :strip_w].reshape(-1, 3).astype(np.float32)
    strip_r = bgr[:, -strip_w:].reshape(-1, 3).astype(np.float32)
    bg_l = np.median(strip_l, axis=0).astype(np.float32)
    bg_r = np.median(strip_r, axis=0).astype(np.float32)
    mad_l = float(np.median(np.abs(strip_l - bg_l)))
    mad_r = float(np.median(np.abs(strip_r - bg_r)))
    # If one edge is contaminated by photo content touching the scan edge, use the cleaner scanner-bed edge for both.
    if float(np.sqrt(np.sum((bg_l - bg_r) ** 2))) > 25.0 or max(mad_l, mad_r) >= 15.0:
        if abs(mad_l - mad_r) >= 6.0:
            clean = bg_l if mad_l < mad_r else bg_r
        else:
            score_l = float(np.max(bg_l) - np.min(bg_l)) + 0.5 * float(np.mean(bg_l))
            score_r = float(np.max(bg_r) - np.min(bg_r)) + 0.5 * float(np.mean(bg_r))
            clean = bg_l if score_l <= score_r else bg_r
        bg_l = bg_r = clean
    bg_med = 0.5 * (bg_l + bg_r)
    t_lin = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    bg_row = (1.0 - t_lin) * bg_l + t_lin * bg_r

    scale = min(1.0, 800.0 / max(h, w))
    small = _u8(cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)) if scale < 1.0 else bgr
    bg_s = _f32(cv2.resize(bg_row, (small.shape[1], 1), interpolation=cv2.INTER_LINEAR))
    dist = np.sqrt(np.sum((small.astype(np.float32) - bg_s) ** 2, axis=2))

    mask = _u8((dist > 22.0).astype(np.uint8) * 255)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    mask = _u8(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k))
    mask = _u8(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n <= 1:
        return PhotoCrop(sub.copy(), smask, (0, 0, w, h), streaks)
    areas = [float(a) for a in np.asarray(stats, dtype=np.int64)[1:, cv2.CC_STAT_AREA]]
    best = 1 + _argbest(areas)
    comp = (np.asarray(labels, dtype=np.int64) == best).astype(np.uint8)
    # If the photo already fills almost the whole scan, keep it whole.
    if float(comp.mean()) >= 0.96:
        return PhotoCrop(sub.copy(), smask, (0, 0, w, h), streaks)

    ys, xs = np.nonzero(comp)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    for _ in range(3):
        c_fill = comp[y0:y1, x0:x1].mean(axis=0)
        r_fill = comp[y0:y1, x0:x1].mean(axis=1)
        gc, gr = np.nonzero(c_fill >= 0.85)[0], np.nonzero(r_fill >= 0.85)[0]
        if gc.size == 0 or gr.size == 0:
            break
        x0, x1 = x0 + int(gc[0]), x0 + int(gc[-1]) + 1
        y0, y1 = y0 + int(gr[0]), y0 + int(gr[-1]) + 1

    fx0 = max(0, round(x0 / scale))
    fy0 = max(0, round(y0 / scale))
    fx1 = min(w, round(x1 / scale))
    fy1 = min(h, round(y1 / scale))
    # Use 3-channel view so grayscale crops get the same shadow-edge trimming as BGR crops.
    rough_bgr = bgr[fy0:fy1, fx0:fx1]
    lx, ty, cw, ch = _trim_shadow_edges(rough_bgr, bg_med)

    inset = max(0, pad_inset)
    ox0 = min(w - 1, fx0 + lx + inset)
    oy0 = min(h - 1, fy0 + ty + inset)
    ox1 = max(ox0 + 1, min(w, fx0 + lx + cw - inset))
    oy1 = max(oy0 + 1, min(h, fy0 + ty + ch - inset))
    return PhotoCrop(
        np.ascontiguousarray(sub[oy0:oy1, ox0:ox1]),
        np.ascontiguousarray(smask[oy0:oy1, ox0:ox1]),
        (ox0, oy0, ox1 - ox0, oy1 - oy0),
        streaks,
    )


def estimate_affine(
    src: Image,
    dst: Image,
    *,
    max_side: int = 1000,
    nfeatures: int = 3000,
    reproj_threshold: float = 5.0,
) -> tuple[int, NDArray[np.float64] | None]:
    """Rotation-invariant SIFT + RANSAC affine estimation mapping `src` into `dst`'s pixel coordinates."""
    hd, wd = int(dst.shape[0]), int(dst.shape[1])
    hs, ws = int(src.shape[0]), int(src.shape[1])
    sd = min(1.0, max_side / max(1, hd, wd))
    ss = min(1.0, max_side / max(1, hs, ws))
    gd = _gray(_u8(cv2.resize(dst, None, fx=sd, fy=sd, interpolation=cv2.INTER_AREA)) if sd < 1.0 else dst)
    gs = _gray(_u8(cv2.resize(src, None, fx=ss, fy=ss, interpolation=cv2.INTER_AREA)) if ss < 1.0 else src)
    sift = cv2.SIFT.create(nfeatures=nfeatures)
    kpd, desd = cast("tuple[Sequence[cv2.KeyPoint], Any]", sift.detectAndCompute(gd, None))
    kps, dess = cast("tuple[Sequence[cv2.KeyPoint], Any]", sift.detectAndCompute(gs, None))
    if desd is None or dess is None or len(kpd) < 8 or len(kps) < 8:
        return 0, None
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(dess, desd, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0, None
    src_pts = np.asarray([kps[m.queryIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2) / ss
    dst_pts = np.asarray([kpd[m.trainIdx].pt for m in good], dtype=np.float32).reshape(-1, 1, 2) / sd
    matrix_raw, inliers_raw = cast(
        "tuple[Any, Any]",
        cv2.estimateAffine2D(src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=reproj_threshold),
    )
    if matrix_raw is None or inliers_raw is None:
        return 0, None
    aff = np.asarray(matrix_raw, dtype=np.float64)
    sx = float(np.hypot(aff[0, 0], aff[1, 0]))
    sy = float(np.hypot(aff[0, 1], aff[1, 1]))
    if not (0.85 <= sx <= 1.15 and 0.85 <= sy <= 1.15):
        return 0, None
    return int(np.asarray(inliers_raw).sum()), aff


def pair_rotated_scans(
    images: Sequence[Image],
    *,
    min_inliers: int = 12,
    min_candidates: int = 15,
    max_side: int = 800,
    nfeatures: int = 1500,
) -> list[ScanPair]:
    """Pair duplicate rotated scans visually while preserving the earliest original order so front/back scans stay adjacent."""
    n = len(images)
    if n == 0:
        return []
    sift = cv2.SIFT.create(nfeatures=nfeatures)
    dess: list[NDArray[np.float32] | None] = []
    areas: list[int] = []
    for img in images:
        h, w = int(img.shape[0]), int(img.shape[1])
        areas.append(max(1, h * w))
        s = min(1.0, max_side / max(1, h, w))
        g = _gray(_u8(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)) if s < 1.0 else img)
        _, des_raw = cast("tuple[Any, Any]", sift.detectAndCompute(g, None))
        dess.append(np.asarray(des_raw, dtype=np.float32) if des_raw is not None else None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    candidates: list[tuple[int, int, int]] = []
    for i in range(n):
        di = dess[i]
        if di is None or len(di) < 2:
            continue
        for j in range(i + 1, n):
            dj = dess[j]
            if dj is None or len(dj) < 2:
                continue
            ratio = areas[i] / areas[j]
            if not (0.75 <= ratio <= 1.33):
                continue
            ms = bf.knnMatch(dj, di, k=2)
            good = sum(1 for pair in ms if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance)
            if good >= min_candidates:
                candidates.append((good, i, j))

    candidates.sort(reverse=True)
    used: set[int] = set()
    pairs: list[ScanPair] = []
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        inliers, aff = estimate_affine(images[j], images[i])
        if inliers >= min_inliers and aff is not None:
            used.add(i)
            used.add(j)
            pairs.append(ScanPair(primary=i, secondary=j, inliers=inliers, affine=aff))

    for i in range(n):
        if i not in used:
            pairs.append(ScanPair(primary=i, secondary=None, inliers=0, affine=None))

    pairs.sort(key=lambda p: p.primary)
    return pairs


def compute_dis_flow_maps(
    ref: Image,
    mov: Image,
    *,
    max_dim: float = 1800.0,
    max_mag: float = 25.0,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute smoothed DIS optical-flow remap grids `(map_x, map_y)` warping `mov` onto `ref`, clamping outlier vectors."""
    h, w = int(ref.shape[0]), int(ref.shape[1])
    flow_scale = min(0.5, max_dim / max(h, w))
    fa = _gray(_u8(cv2.resize(ref, None, fx=flow_scale, fy=flow_scale, interpolation=cv2.INTER_AREA)))
    fb = _gray(_u8(cv2.resize(mov, None, fx=flow_scale, fy=flow_scale, interpolation=cv2.INTER_AREA)))
    dis = cv2.DISOpticalFlow.create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow_buf = np.zeros((fa.shape[0], fa.shape[1], 2), dtype=np.float32)
    flow_s = _f32(dis.calc(fa, fb, flow_buf))
    flow_s = _f32(cv2.GaussianBlur(flow_s, (15, 15), 0))
    flow = _f32(cv2.resize(flow_s, (w, h), interpolation=cv2.INTER_LINEAR)) / flow_scale
    if max_mag > 0.0:
        mag = np.hypot(flow[..., 0], flow[..., 1])
        over = mag > max_mag
        if bool(over.any()):
            flow[over] = 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    return xx.astype(np.float32) + flow[..., 0], yy.astype(np.float32) + flow[..., 1]


def _diff_col_profile(
    diff_s: NDArray[np.float32],
    valid: NDArray[np.bool_],
    *,
    window: int = 61,
    min_valid: int | None = None,
) -> NDArray[np.float32]:
    """Compute a 1D high-pass per-column signed median residual along the scanner's native vertical axis.

    True scene details cancel out in `diff_s = scan - other_aligned`, leaving only 1D column-locked
    scanner artifacts (subtle stuck sensor pixels, glass smudges, and fixed-pattern banding).
    """
    is_color = diff_s.ndim == 3
    arr = diff_s.astype(np.float32, copy=True) if is_color else diff_s.astype(np.float32, copy=True)[..., None]
    h, w = int(arr.shape[0]), int(arr.shape[1])
    req_valid = max(24, h // 4) if min_valid is None else min_valid
    arr[~valid] = np.nan
    counts = valid.sum(axis=0)
    med = np.zeros((w, int(arr.shape[2])), dtype=np.float32)
    good = counts >= req_valid
    if bool(good.any()):
        med[good] = np.nanmedian(arr[:, good, :], axis=0).astype(np.float32)
    k = min(window, w)
    if k % 2 == 0:
        k -= 1
    if k < 3:
        hp = np.zeros_like(med, dtype=np.float32)
    else:
        pad = k // 2
        padded = _f32(cv2.copyMakeBorder(med, pad, pad, 0, 0, cv2.BORDER_REPLICATE))
        win = cast("Any", np.lib.stride_tricks).sliding_window_view(padded, k, axis=0)
        hp = _f32(med - np.median(win, axis=-1))
        hp[~good] = 0.0
    return hp if is_color else hp[:, 0]


def align_and_merge_scans(
    base: Image,
    base_mask: Image,
    other: Image,
    other_mask: Image,
    *,
    affine: NDArray[np.float64] | None = None,
    refine_ecc: bool = True,
    refine_flow: bool = True,
    crop_common: bool = True,
    disagree_thresh: float = 22.0,
    outlier_margin: float = 12.0,
    diff_destripe: bool = True,
    diff_streak_thresh: float = 2.2,
    diff_profile_window: int = 61,
) -> MergeResult:
    """Align `other` onto `base` and merge both scans with streak masking, dust/hair outlier rejection, and intersection inpainting."""
    ha, wa = int(base.shape[0]), int(base.shape[1])
    hb, wb = int(other.shape[0]), int(other.shape[1])
    aff = affine
    if aff is None:
        _, aff = estimate_affine(other, base)
    if aff is None:
        # Registration failed: return streak-repaired `base` without blending a misaligned second pass (avoids ghosting).
        return MergeResult(
            image=remove_streaks(base),
            inpainted_pixels=0,
            outlier_pixels_a=0,
            outlier_pixels_b=0,
            ecc_correlation=None,
            aligned=False,
        )

    ecc_cc: float | None = None
    if refine_ecc and min(ha, wa, hb, wb) >= 32:
        ecc_scale = min(1.0, 1500.0 / max(ha, wa))
        ga = _gray(
            _u8(cv2.resize(base, None, fx=ecc_scale, fy=ecc_scale, interpolation=cv2.INTER_AREA))
            if ecc_scale < 1.0
            else base
        )
        gb = _gray(
            _u8(cv2.resize(other, None, fx=ecc_scale, fy=ecc_scale, interpolation=cv2.INTER_AREA))
            if ecc_scale < 1.0
            else other
        )
        m_inv = np.asarray(cv2.invertAffineTransform(aff), dtype=np.float32)
        m_inv[0, 2] *= ecc_scale
        m_inv[1, 2] *= ecc_scale
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
        try:
            cc, m_refined = cv2.findTransformECC(ga, gb, m_inv, cv2.MOTION_AFFINE, criteria)
            m_refined = np.asarray(m_refined, dtype=np.float64)
            m_refined[0, 2] /= ecc_scale
            m_refined[1, 2] /= ecc_scale
            aff = np.asarray(cv2.invertAffineTransform(m_refined), dtype=np.float64)
            ecc_cc = float(cc)
        except cv2.error:
            pass

    b_al = _u8(cv2.warpAffine(other, aff, (wa, ha), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
    mb_al = _u8(
        cv2.warpAffine(
            other_mask, aff, (wa, ha), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
        )
    )
    valid_b = _u8(
        cv2.warpAffine(
            np.full((hb, wb), 255, dtype=np.uint8),
            aff,
            (wa, ha),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    )

    # Sheet-fed ADF scanners introduce 3-10 px of non-rigid elastic feed jitter that a global affine cannot remove;
    # smoothed DIS optical flow snaps fine textures (e.g. fabric pinstripes) back into sub-pixel phase in ~0.2 s.
    flow_maps: tuple[NDArray[np.float32], NDArray[np.float32]] | None = None
    if refine_flow and min(ha, wa) >= 64:
        map_x, map_y = compute_dis_flow_maps(base, b_al, max_dim=1800.0, max_mag=25.0)
        flow_maps = (map_x, map_y)
        b_al = _u8(cv2.remap(b_al, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
        mb_al = _u8(
            cv2.remap(
                mb_al, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )
        )
        valid_b = _u8(
            cv2.remap(
                valid_b, map_x, map_y, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )
        )

    af = base.astype(np.float32)
    bf = b_al.astype(np.float32)
    base_mask_eff = base_mask

    # Dual-scan native-axis differential destriping: when the two passes are rotated relative to each other
    # (so their vertical scanner axes are distinct), true scene detail cancels out in `scan - aligned_other`,
    # exposing subtle 1D column-locked scanner sensor streaks and glass-smudge bands along each scan's native axis.
    is_rotated = abs(float(aff[0, 1])) > 0.25 or abs(float(aff[1, 0])) > 0.25
    if diff_destripe and is_rotated and diff_streak_thresh > 0.0 and min(ha, wa, hb, wb) >= 32:
        k5x1 = np.ones((1, 5), dtype=np.uint8)
        dead_zone = 0.6
        valid_b_bool = (valid_b > 0) & (mb_al <= 10)
        hp_a = _diff_col_profile(af - bf, valid_b_bool, window=diff_profile_window)
        mag_a = np.max(np.abs(hp_a), axis=1) if hp_a.ndim == 2 else np.abs(hp_a)
        bad_a = cv2.dilate(_u8((mag_a >= diff_streak_thresh).astype(np.uint8).reshape(1, -1)), k5x1).ravel() > 0
        if bad_a.any():
            base_mask_eff = base_mask.copy()
            # Only hard-mask where the orthogonal pass actually covers so sole-source borders are never Telea-inpainted.
            base_mask_eff[valid_b_bool & bad_a[None, :]] = 255
        sub_a = _f32(
            np.sign(hp_a)
            * np.minimum(np.maximum(np.abs(hp_a) - dead_zone, 0.0), max(0.0, diff_streak_thresh - dead_zone))
        )
        af = _f32(np.minimum(np.maximum(af - (sub_a[None, :, :] if af.ndim == 3 else sub_a[None, :]), 0.0), 255.0))

        aff_inv = np.asarray(cv2.invertAffineTransform(aff), dtype=np.float64)
        a_in_b = _u8(cv2.warpAffine(base, aff_inv, (wb, hb), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
        ma_in_b = _u8(
            cv2.warpAffine(
                base_mask_eff,
                aff_inv,
                (wb, hb),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255,
            )
        )
        va_in_b = _u8(
            cv2.warpAffine(
                np.full((ha, wa), 255, dtype=np.uint8),
                aff_inv,
                (wb, hb),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        )
        if flow_maps is not None and min(hb, wb) >= 64:
            inv_mx, inv_my = compute_dis_flow_maps(other, a_in_b, max_dim=1800.0, max_mag=25.0)
            a_in_b = _u8(
                cv2.remap(a_in_b, inv_mx, inv_my, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            )
            ma_in_b = _u8(
                cv2.remap(
                    ma_in_b,
                    inv_mx,
                    inv_my,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=255,
                )
            )
            va_in_b = _u8(
                cv2.remap(
                    va_in_b,
                    inv_mx,
                    inv_my,
                    interpolation=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
            )
        valid_a_in_b = (va_in_b > 0) & (ma_in_b <= 10)
        hp_b = _diff_col_profile(
            other.astype(np.float32) - a_in_b.astype(np.float32), valid_a_in_b, window=diff_profile_window
        )
        mag_b = np.max(np.abs(hp_b), axis=1) if hp_b.ndim == 2 else np.abs(hp_b)
        bad_b = cv2.dilate(_u8((mag_b >= diff_streak_thresh).astype(np.uint8).reshape(1, -1)), k5x1).ravel() > 0
        sub_b = _f32(
            np.sign(hp_b)
            * np.minimum(np.maximum(np.abs(hp_b) - dead_zone, 0.0), max(0.0, diff_streak_thresh - dead_zone))
        )
        other_clean = _u8(
            np.minimum(
                np.maximum(other.astype(np.float32) - (sub_b[None, :, :] if other.ndim == 3 else sub_b[None, :]), 0.0),
                255.0,
            )
        )
        other_mask_eff = other_mask
        if bad_b.any():
            other_mask_eff = other_mask.copy()
            other_mask_eff[valid_a_in_b & bad_b[None, :]] = 255
        b_al = _u8(
            cv2.warpAffine(other_clean, aff, (wa, ha), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        )
        mb_al = _u8(
            cv2.warpAffine(
                other_mask_eff, aff, (wa, ha), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )
        )
        if flow_maps is not None:
            map_x, map_y = flow_maps
            b_al = _u8(cv2.remap(b_al, map_x, map_y, interpolation=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE))
            mb_al = _u8(
                cv2.remap(
                    mb_al, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255
                )
            )
        bf = b_al.astype(np.float32)

    diff = np.abs(af - bf).max(axis=2) if base.ndim == 3 else np.abs(af - bf)
    med_a = cv2.medianBlur(base, 7).astype(np.float32)
    med_b = cv2.medianBlur(b_al, 7).astype(np.float32)
    dev_a = np.abs(af - med_a).max(axis=2) if base.ndim == 3 else np.abs(af - med_a)
    dev_b = np.abs(bf - med_b).max(axis=2) if base.ndim == 3 else np.abs(bf - med_b)

    wa_map = (base_mask_eff == 0).astype(np.float32)
    wb_map = ((mb_al <= 10) & (valid_b > 0)).astype(np.float32)

    disagree = (diff > disagree_thresh) & (wa_map > 0) & (wb_map > 0)
    k3 = np.ones((3, 3), dtype=np.uint8)
    # Require the clean pass to be locally smooth (dev < 14) so genuine high-contrast photo edges never trigger hard switching.
    a_out = cv2.dilate(_u8(disagree & (dev_a > dev_b + outlier_margin) & (dev_b < 14.0)), k3) > 0
    b_out = cv2.dilate(_u8(disagree & (dev_b > dev_a + outlier_margin) & (dev_a < 14.0)), k3) > 0
    mask_a_out = a_out & ~b_out
    mask_b_out = b_out & ~a_out
    wa_map[mask_a_out] = 0.0
    wb_map[mask_b_out] = 0.0

    # Soften transitions on usable neighbours while keeping hard-masked streak/outlier pixels strictly excluded (0.0).
    wa_s = _f32(cv2.GaussianBlur(wa_map, (3, 3), 0)) * wa_map
    wb_s = _f32(cv2.GaussianBlur(wb_map, (3, 3), 0)) * wb_map
    wsum = wa_s + wb_s
    both_bad = wsum < 1e-3
    safe_sum = wsum.copy()
    safe_sum[both_bad] = 1.0
    if base.ndim == 3:
        merged_f = (af * wa_s[..., None] + bf * wb_s[..., None]) / safe_sum[..., None]
    else:
        merged_f = (af * wa_s + bf * wb_s) / safe_sum
    merged = np.minimum(np.maximum(np.rint(merged_f), 0.0), 255.0).astype(np.uint8)

    n_inpainted = int(both_bad.sum())
    if n_inpainted > 0:
        inpaint_mask = _u8(cv2.dilate(_u8(both_bad.astype(np.uint8) * 255), k3))
        merged = _u8(cv2.inpaint(merged, inpaint_mask, 3, cv2.INPAINT_TELEA))

    if crop_common:
        vb = valid_b > 0
        ys, xs = np.nonzero(vb)
        if xs.size > 0 and ys.size > 0:
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            for _ in range(3):
                sub_vb = vb[y0:y1, x0:x1]
                gc = np.nonzero(sub_vb.mean(axis=0) >= 0.95)[0]
                gr = np.nonzero(sub_vb.mean(axis=1) >= 0.95)[0]
                if gc.size == 0 or gr.size == 0:
                    break
                nx0, nx1 = x0 + int(gc[0]), x0 + int(gc[-1]) + 1
                ny0, ny1 = y0 + int(gr[0]), y0 + int(gr[-1]) + 1
                if (nx0, nx1, ny0, ny1) == (x0, x1, y0, y1):
                    break
                x0, x1, y0, y1 = nx0, nx1, ny0, ny1
            if x1 - x0 > 32 and y1 - y0 > 32:
                merged = np.ascontiguousarray(merged[y0:y1, x0:x1])

    return MergeResult(
        image=merged,
        inpainted_pixels=n_inpainted,
        outlier_pixels_a=int(mask_a_out.sum()),
        outlier_pixels_b=int(mask_b_out.sum()),
        ecc_correlation=ecc_cc,
    )


@dataclass(frozen=True)
class PhotoRectify:
    """Result of rectifying a photographed physical print from normalized 0..1000 corners."""

    image: Image
    corners: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    snapped_sides: tuple[str, ...]
    confidence: float = 1.0


def _line_from_pts(p1: tuple[float, float], p2: tuple[float, float]) -> tuple[float, float, float]:
    x1, y1 = p1
    x2, y2 = p2
    a = y1 - y2
    b = x2 - x1
    norm = math.hypot(a, b)
    if norm < 1e-9:
        return (0.0, 1.0, -y1)
    a, b = a / norm, b / norm
    return (a, b, -(a * x1 + b * y1))


def _intersect_lines(l1: tuple[float, float, float], l2: tuple[float, float, float]) -> tuple[float, float] | None:
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-6:
        return None
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def _snap_edge_to_lsd(
    p1: tuple[float, float],
    p2: tuple[float, float],
    segs: NDArray[np.float32],
    w: int,
    h: int,
    side: str,
) -> tuple[tuple[float, float, float], bool, bool]:
    """Snap a proposed edge `(p1 -> p2)` to collinear LSD segments; returns `(line, is_frame, snapped)`."""
    margin = 6.0
    if side == "top" and p1[1] <= margin and p2[1] <= margin:
        return ((0.0, 1.0, 0.0), True, False)
    if side == "bottom" and p1[1] >= h - 1 - margin and p2[1] >= h - 1 - margin:
        return ((0.0, -1.0, float(h - 1)), True, False)
    if side == "left" and p1[0] <= margin and p2[0] <= margin:
        return ((1.0, 0.0, 0.0), True, False)
    if side == "right" and p1[0] >= w - 1 - margin and p2[0] >= w - 1 - margin:
        return ((-1.0, 0.0, float(w - 1)), True, False)

    a0, b0, c0 = _line_from_pts(p1, p2)
    if (
        (side == "top" and b0 < 0.0)
        or (side == "bottom" and b0 > 0.0)
        or (side == "left" and a0 < 0.0)
        or (side == "right" and a0 > 0.0)
    ):
        a0, b0, c0 = -a0, -b0, -c0

    ang0 = math.atan2(p2[1] - p1[1], p2[0] - p1[0]) % math.pi
    tol_dist = 0.045 * min(w, h)
    tol_ang = math.radians(7.0)
    span = math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    pts: list[tuple[float, float]] = []
    wts: list[float] = []
    total_len = 0.0
    for row in segs:
        x1, y1, x2, y2 = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 12.0:
            continue
        ang = math.atan2(y2 - y1, x2 - x1) % math.pi
        if min(abs(ang - ang0), math.pi - abs(ang - ang0)) > tol_ang:
            continue
        if max(abs(a0 * x1 + b0 * y1 + c0), abs(a0 * x2 + b0 * y2 + c0)) > tol_dist:
            continue
        pts.extend([(x1, y1), (x2, y2)])
        wts.extend([length, length])
        total_len += length

    if total_len < 0.18 * span or len(pts) < 2:
        return ((a0, b0, c0), False, False)

    pts_arr = np.asarray(pts, dtype=np.float64)
    w_arr = np.asarray(wts, dtype=np.float64)
    mean_p = np.average(pts_arr, axis=0, weights=w_arr)
    diff = pts_arr - mean_p
    cov = (diff.T * w_arr) @ diff
    _, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, 1]
    a, b = -float(direction[1]), float(direction[0])
    c = -(a * float(mean_p[0]) + b * float(mean_p[1]))
    if a * a0 + b * b0 < 0.0:
        a, b, c = -a, -b, -c
    return ((a, b, c), False, True)


def rectify_photo_quad(
    img: Image,
    corners_norm: Mapping[str, Sequence[float]],
    *,
    snap_lsd: bool = True,
    pad_inset: int = 3,
) -> PhotoRectify:
    """Perspective-rectify a phone/camera photograph of a physical print using normalized `0..1000` corners.

    `corners_norm` maps `'tl'`, `'tr'`, `'br'`, `'bl'` to `[x, y]` in `0..1000` (where an edge flush with the camera
    frame sits at `0` or `1000`). Non-frame edges are optionally refined to sub-pixel collinear OpenCV LSD line
    segments before homography warping (`cv2.INTER_LANCZOS4`), trimming `pad_inset` px along detected print borders."""
    h, w = int(img.shape[0]), int(img.shape[1])
    full_corners = ((0.0, 0.0), (float(w - 1), 0.0), (float(w - 1), float(h - 1)), (0.0, float(h - 1)))
    if h < 40 or w < 40:
        return PhotoRectify(img.copy(), full_corners, ())

    scale = min(1.0, 800.0 / max(h, w))
    small = _u8(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)) if scale < 1.0 else img
    segs = np.zeros((0, 4), dtype=np.float32)
    if snap_lsd:
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        raw_lines: Any = lsd.detect(_gray(small))[0]
        if raw_lines is not None:
            segs = _f32(raw_lines.reshape(-1, 4) / scale)

    def _pt(key: str) -> tuple[float, float]:
        xy = corners_norm[key]
        x = max(0.0, min(1000.0, float(xy[0]))) / 1000.0 * (w - 1)
        y = max(0.0, min(1000.0, float(xy[1]))) / 1000.0 * (h - 1)
        return (x, y)

    tl0, tr0, br0, bl0 = _pt("tl"), _pt("tr"), _pt("br"), _pt("bl")
    inset = max(0.0, float(pad_inset))
    frame_lines: dict[str, tuple[float, float, float]] = {
        "top": (0.0, 1.0, 0.0),
        "bottom": (0.0, -1.0, float(h - 1)),
        "left": (1.0, 0.0, 0.0),
        "right": (-1.0, 0.0, float(w - 1)),
    }
    lines: dict[str, tuple[float, float, float]] = {}
    snapped: list[str] = []
    non_frame_proposed = 0
    rejected_unsnapped = 0
    any_non_frame = False
    for side, (p1, p2) in (("top", (tl0, tr0)), ("right", (tr0, br0)), ("bottom", (br0, bl0)), ("left", (bl0, tl0))):
        (a, b, c), is_frame, did_snap = _snap_edge_to_lsd(p1, p2, segs, w, h, side)
        if not is_frame:
            non_frame_proposed += 1
            ang = abs(math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])))
            dev = min(ang, 180.0 - ang) if side in ("top", "bottom") else abs(90.0 - ang)
            # Reject an extreme skewed edge (>12 deg) that has zero LSD line support (typically a hallucinated interior object).
            if snap_lsd and not did_snap and dev > 12.0:
                lines[side] = frame_lines[side]
                rejected_unsnapped += 1
                continue
            any_non_frame = True
        if did_snap:
            snapped.append(side)
        lines[side] = (a, b, c if is_frame else c - inset)

    if not any_non_frame:
        conf = 1.0 if rejected_unsnapped == 0 else max(0.2, 1.0 - 0.35 * rejected_unsnapped)
        return PhotoRectify(img.copy(), full_corners, (), confidence=round(conf, 3))

    tl = _intersect_lines(lines["top"], lines["left"]) or tl0
    tr = _intersect_lines(lines["top"], lines["right"]) or tr0
    br = _intersect_lines(lines["bottom"], lines["right"]) or br0
    bl = _intersect_lines(lines["bottom"], lines["left"]) or bl0
    quad = np.asarray([tl, tr, br, bl], dtype=np.float32)
    margin = float(max(w, h)) * 0.25
    out_of_bounds = any(
        px < -margin or px > w + margin or py < -margin or py > h + margin for px, py in (tl, tr, br, bl)
    )
    if out_of_bounds or not cv2.isContourConvex(quad) or float(cv2.contourArea(quad)) < 0.25 * (w * h):
        return PhotoRectify(img.copy(), full_corners, (), confidence=0.1)

    pts_q = (tl, tr, br, bl)
    max_corner_dev = 0.0
    for i in range(4):
        prev_p, cur_p, next_p = pts_q[(i - 1) % 4], pts_q[i], pts_q[(i + 1) % 4]
        v1 = (prev_p[0] - cur_p[0], prev_p[1] - cur_p[1])
        v2 = (next_p[0] - cur_p[0], next_p[1] - cur_p[1])
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
            max_corner_dev = max(max_corner_dev, abs(math.degrees(math.acos(cos_a)) - 90.0))

    rect_score = max(0.0, 1.0 - max(0.0, max_corner_dev - 10.0) / 25.0)
    lsd_score = (len(snapped) / non_frame_proposed) if (snap_lsd and non_frame_proposed > 0) else 1.0
    penalty = max(0.2, 1.0 - 0.30 * rejected_unsnapped)
    confidence = round(max(0.0, min(1.0, rect_score * (0.45 + 0.55 * lsd_score) * penalty)), 3)

    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    out_w = max(32, round(max(_dist(tl, tr), _dist(bl, br))))
    out_h = max(32, round(max(_dist(tl, bl), _dist(tr, br))))
    dst = np.asarray([[0.0, 0.0], [out_w - 1, 0.0], [out_w - 1, out_h - 1], [0.0, out_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(quad, dst)
    warped = _u8(
        cv2.warpPerspective(img, mat, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    )
    out_corners = (
        (float(quad[0, 0]), float(quad[0, 1])),
        (float(quad[1, 0]), float(quad[1, 1])),
        (float(quad[2, 0]), float(quad[2, 1])),
        (float(quad[3, 0]), float(quad[3, 1])),
    )
    return PhotoRectify(warped, out_corners, tuple(snapped), confidence=confidence)
