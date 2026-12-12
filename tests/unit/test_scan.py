"""Unit tests for strata_python.scan: streak detection/repair, photo cropping, rotated-pass pairing, and merging."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from strata_python import scan


def _textured_photo(h: int = 240, w: int = 360, seed: int = 42) -> scan.Image:
    """Rich synthetic photo with distinct shapes, text-like strokes, and noise so SIFT + ECC lock cleanly."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(40, 180, size=(h, w, 3), dtype=np.uint8), (5, 5), 0)
    # Smooth gradients + distinct geometric features at asymmetric positions (not rotationally symmetric)
    cv2.rectangle(img, (20, 20), (140, 100), (200, 90, 40), -1)
    cv2.circle(img, (260, 70), 38, (40, 190, 80), -1)
    cv2.line(img, (30, 210), (330, 140), (230, 220, 40), 5)
    cv2.putText(img, "SCAN 1989", (40, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (240, 240, 240), 3, cv2.LINE_AA)
    cv2.circle(img, (90, 195), 22, (180, 50, 200), 3)
    return np.ascontiguousarray(img)


def _embed_on_adf_page(photo: scan.Image, *, page_h: int = 560, page_w: int = 500, shadow_w: int = 10) -> scan.Image:
    """Place `photo` centred in the top active strip of a grey scanner bed with pure-white ADF padding below."""
    ph, pw = photo.shape[:2]
    page = np.full((page_h, page_w, 3), 255, dtype=np.uint8)
    active_h = ph + 16
    # Grey scanner bed with gentle left-to-right lamp falloff
    for x in range(page_w):
        t = x / max(1, page_w - 1)
        page[:active_h, x] = np.rint([108 + 4 * t, 102 + 4 * t, 91 + 4 * t]).astype(np.uint8)
    x0 = (page_w - pw) // 2
    y0 = 8
    if shadow_w > 0:
        page[y0 : y0 + ph, max(0, x0 - shadow_w) : x0] = np.array([78, 74, 68], dtype=np.uint8)
    page[y0 : y0 + ph, x0 : x0 + pw] = photo
    return page


def test_active_scan_rows_trims_white_padding_and_handles_empty() -> None:
    empty = np.zeros((0, 10, 3), dtype=np.uint8)
    assert scan.active_scan_rows(empty) == 0

    img = np.full((200, 100, 3), 255, dtype=np.uint8)
    img[:120, :] = 100
    # A narrow 1 px streak extending into the white tail must not defeat trimming
    img[:, 50] = 200
    assert scan.active_scan_rows(img) == 120

    gray = np.full((200, 100), 255, dtype=np.uint8)
    gray[:80, :] = 50
    assert scan.active_scan_rows(gray) == 80

    all_white = np.full((50, 50, 3), 255, dtype=np.uint8)
    assert scan.active_scan_rows(all_white) == 50


def test_find_streaks_detects_bright_and_dust_streaks_with_white_padding() -> None:
    photo = _textured_photo(220, 300)
    page = _embed_on_adf_page(photo, page_h=480, page_w=420, shadow_w=0)
    # Inject a bright stuck-pixel streak and a dark/grey dust-on-glass streak across the active strip only
    active_h = scan.active_scan_rows(page)
    page[:active_h, 160:163] = 250  # bright stuck pixel
    page[:active_h, 250:252] = np.clip(page[:active_h, 250:252].astype(np.int16) - 35, 0, 255).astype(np.uint8)

    all_streaks = scan.find_streaks(page)
    bright_streaks = scan.find_streaks(page, bright_only=True)
    assert any(x0 <= 161 <= x1 for x0, x1 in all_streaks)
    assert any(x0 <= 250 <= x1 for x0, x1 in all_streaks)
    assert any(x0 <= 161 <= x1 for x0, x1 in bright_streaks)
    assert not any(x0 <= 250 <= x1 for x0, x1 in bright_streaks)

    # Photo edges (step edges against grey bed) must NOT be misclassified as streaks
    x_left = (420 - 300) // 2
    assert not any(abs(x0 - x_left) <= 2 for x0, _ in all_streaks)


def test_find_streaks_tiny_and_clean_images() -> None:
    tiny = np.full((10, 10, 3), 120, dtype=np.uint8)
    assert scan.find_streaks(tiny) == []

    clean = np.full((80, 100), 120, dtype=np.uint8)
    assert scan.find_streaks(clean) == []


def test_streak_mask_and_remove_streaks() -> None:
    img = np.full((100, 120, 3), 100, dtype=np.uint8)
    img[:, 60:62] = 240  # strong bright stuck pixel
    streaks = scan.find_streaks(img)
    assert streaks == [(60, 61)]

    mask = scan.streak_mask(img, streaks, pad=2, strong_pad=4)
    assert mask.shape == (100, 120)
    assert int(mask[:, 56:66].min()) == 255
    assert int(mask[:, 50].max()) == 0

    repaired = scan.remove_streaks(img, streaks)
    assert np.all(repaired[:, 60:62] == 100)
    # No streaks -> returns input unchanged
    clean = np.full((100, 120, 3), 100, dtype=np.uint8)
    assert scan.remove_streaks(clean) is clean
    assert int(scan.streak_mask(clean).max()) == 0


def test_crop_scanned_photo_trims_bed_padding_and_shadow() -> None:
    photo = _textured_photo(220, 300)
    page = _embed_on_adf_page(photo, page_h=520, page_w=460, shadow_w=12)
    active_h = scan.active_scan_rows(page)
    page[:active_h, 210:212] = 250  # vertical streak inside photo

    cropped = scan.crop_scanned_photo(page, pad_inset=2)
    ch, cw = cropped.image.shape[:2]
    # Should closely match the 300x220 photo (within a few pixels of inset/rounding)
    assert 280 <= cw <= 305
    assert 200 <= ch <= 225
    assert cropped.streak_mask.shape == (ch, cw)
    assert int(cropped.streak_mask.max()) == 255
    assert len(cropped.streaks) >= 1


def test_crop_scanned_photo_handles_tiny_and_full_bleed() -> None:
    tiny = np.full((20, 20, 3), 80, dtype=np.uint8)
    res_tiny = scan.crop_scanned_photo(tiny)
    assert res_tiny.box == (0, 0, 20, 20)

    # Full-bleed photo with no scanner bed (uniformly different from edges? No: all same colour -> no component)
    flat = np.full((100, 100), 150, dtype=np.uint8)
    res_flat = scan.crop_scanned_photo(flat)
    assert res_flat.box == (0, 0, 100, 100)


def test_pair_rotated_scans_pairs_90deg_duplicates_and_preserves_order() -> None:
    p1_front = _textured_photo(220, 320, seed=1)
    p1_back = _textured_photo(220, 320, seed=2)
    p2_single = _textured_photo(220, 320, seed=3)

    p1_front_rot = np.ascontiguousarray(np.rot90(p1_front, 1))
    p1_back_rot = np.ascontiguousarray(np.rot90(p1_back, 3))

    # Order: [p1_front, p1_back, p2_single, p1_front_rot, p1_back_rot]
    pairs = scan.pair_rotated_scans([p1_front, p1_back, p2_single, p1_front_rot, p1_back_rot])
    assert [(p.primary, p.secondary) for p in pairs] == [(0, 3), (1, 4), (2, None)]
    assert pairs[0].inliers >= 12
    assert pairs[0].affine is not None
    assert pairs[1].inliers >= 12
    assert pairs[1].affine is not None
    assert pairs[2].affine is None
    assert scan.pair_rotated_scans([]) == []


def test_align_and_merge_scans_removes_perpendicular_streaks_and_dust() -> None:
    clean = _textured_photo(240, 360, seed=7)

    # Pass 1: clean photo + bright vertical streak at x=120 + a bright dust blob at (y=60, x=240)
    pass1 = clean.copy()
    pass1[:, 119:121] = 252
    cv2.circle(pass1, (240, 60), 2, (255, 255, 255), -1)
    mask1 = scan.streak_mask(pass1, [(119, 120)])

    # Pass 2: rotated 90° CCW + perpendicular bright vertical streak at x=100 + dark hair/speck
    pass2 = np.ascontiguousarray(np.rot90(clean, 1))
    pass2[:, 99:101] = 252
    cv2.circle(pass2, (160, 120), 2, (0, 0, 0), -1)
    mask2 = scan.streak_mask(pass2, [(99, 100)])

    res = scan.align_and_merge_scans(pass1, mask1, pass2, mask2, refine_ecc=True, crop_common=False)
    assert res.image.shape == clean.shape
    assert res.inpainted_pixels > 0  # tiny intersection of the two perpendicular streaks
    assert res.ecc_correlation is not None
    assert res.ecc_correlation > 0.75

    # Merged image must be much closer to ground truth than either pass alone, especially along both streaks
    err_merged = float(np.abs(res.image.astype(np.float32) - clean.astype(np.float32)).mean())
    err_p1 = float(np.abs(pass1.astype(np.float32) - clean.astype(np.float32)).mean())
    assert err_merged < err_p1
    assert err_merged < 3.0
    # Verify the streak column x=120 was cleanly recovered from pass 2 (away from intersection)
    assert float(np.abs(res.image[20:100, 120].astype(np.float32) - clean[20:100, 120].astype(np.float32)).mean()) < 4.0
    # Verify the dust speck at (60, 240) in pass 1 was rejected
    assert float(np.abs(res.image[60, 240].astype(np.float32) - clean[60, 240].astype(np.float32)).max()) < 15.0


def test_align_and_merge_scans_grayscale_and_crop_common() -> None:
    clean = cv2.cvtColor(_textured_photo(180, 260, seed=9), cv2.COLOR_BGR2GRAY)
    mask = np.zeros(clean.shape, dtype=np.uint8)
    # Shift other by 6px right to exercise crop_common
    other = np.roll(clean, 6, axis=1)
    other[:, :6] = 0
    res = scan.align_and_merge_scans(clean, mask, other, mask, refine_ecc=False, crop_common=True)
    assert res.image.ndim == 2
    assert res.image.shape[1] < clean.shape[1]

    # 10% horizontal shift still crops to the exact overlap (CodeRabbit review)
    base_sq = np.full((200, 200, 3), 100, dtype=np.uint8)
    base_sq[:, 50] = 250
    other_sq = np.full((200, 200, 3), 100, dtype=np.uint8)
    m_one = scan.streak_mask(base_sq, [(50, 50)], pad=0, strong_pad=0)
    m_zero = np.zeros((200, 200), dtype=np.uint8)
    # 1-column excluded streak stays strictly 0 weight after feathering (returns 100, not 150)
    res_1px = scan.align_and_merge_scans(
        base_sq,
        m_one,
        other_sq,
        m_zero,
        affine=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        refine_ecc=False,
        crop_common=False,
    )
    assert np.all(res_1px.image[:, 50] == 100)
    res_shift = scan.align_and_merge_scans(
        other_sq,
        m_zero,
        other_sq,
        m_zero,
        affine=np.array([[1.0, 0.0, -20.0], [0.0, 1.0, 0.0]]),
        refine_ecc=False,
        crop_common=True,
    )
    assert res_shift.image.shape[:2] == (200, 180)


def test_estimate_affine_rejects_flat_images() -> None:
    a = np.full((100, 100, 3), 128, dtype=np.uint8)
    b = np.full((100, 100, 3), 128, dtype=np.uint8)
    inliers, aff = scan.estimate_affine(a, b)
    assert inliers == 0
    assert aff is None


@pytest.mark.parametrize("bad_scale", [0.5, 2.0])
def test_estimate_affine_rejects_out_of_range_scale(bad_scale: float) -> None:
    a = _textured_photo(240, 360, seed=11)
    b = cv2.resize(a, None, fx=bad_scale, fy=bad_scale, interpolation=cv2.INTER_AREA)
    inliers, aff = scan.estimate_affine(b, a)
    assert inliers == 0
    assert aff is None


def test_edge_cases_black_rows_border_streaks_all_shadows_and_fallbacks() -> None:
    # Mostly black top half -> streak ignored
    black_top = np.zeros((100, 100, 3), dtype=np.uint8)
    black_top[50:, :] = 100
    black_top[:, 50:52] = 250
    assert scan.find_streaks(black_top) == []

    # Out-of-bounds streak passed to remove_streaks is skipped safely
    img = np.full((60, 60, 3), 100, dtype=np.uint8)
    assert np.array_equal(scan.remove_streaks(img, [(0, 1), (58, 59)]), img)

    # Full-bleed colourful photo (differs from edges everywhere -> >96% component -> kept whole)
    full = np.full((120, 120, 3), (30, 180, 220), dtype=np.uint8)
    full[:, :4] = (100, 100, 100)
    full[:, -4:] = (100, 100, 100)
    res_full = scan.crop_scanned_photo(full)
    assert res_full.image.shape[0] == 120

    # Shadow on all 4 sides of a photo
    photo = _textured_photo(200, 280, seed=13)
    page = np.full((320, 380, 3), (108, 102, 92), dtype=np.uint8)
    # Place shadow border around all 4 sides
    page[40:260, 40:340] = (80, 76, 70)
    page[50:250, 50:330] = photo
    cropped = scan.crop_scanned_photo(page, pad_inset=2)
    assert 260 <= cropped.image.shape[1] <= 290
    assert 180 <= cropped.image.shape[0] <= 210

    # Pair with flat image + mismatched-area image -> both returned unpaired
    flat = np.full((120, 120, 3), 120, dtype=np.uint8)
    big = _textured_photo(300, 400, seed=14)
    small = _textured_photo(100, 120, seed=15)
    pairs = scan.pair_rotated_scans([flat, big, small])
    assert [(p.primary, p.secondary) for p in pairs] == [(0, None), (1, None), (2, None)]

    # Fallback when SIFT finds no matches (flat images): returns unblended streak-repaired base with aligned=False
    m = np.zeros((64, 64), dtype=np.uint8)
    res_flat = scan.align_and_merge_scans(flat[:64, :64], m, flat[:64, :64], m, refine_ecc=True, crop_common=False)
    assert res_flat.image.shape == (64, 64, 3)
    assert res_flat.aligned is False


def test_crop_grayscale_trims_shadows_and_edge_touching_photo() -> None:
    # Grayscale crop trims shadow borders the same as 3-channel inputs
    gray = np.full((320, 380), 100, dtype=np.uint8)
    gray[40:260, 40:340] = 75
    gray[50:250, 50:330] = 180
    cropped_gray = scan.crop_scanned_photo(gray, pad_inset=0)
    assert cropped_gray.image.ndim == 2
    assert cropped_gray.image.shape == (200, 280)

    # Photo touching the left scan edge does not contaminate the background estimate
    edge_img = np.full((100, 100, 3), 100, dtype=np.uint8)
    edge_img[:, :60] = 180
    cropped_edge = scan.crop_scanned_photo(edge_img, pad_inset=0)
    assert cropped_edge.box == (0, 0, 60, 100)

    # Textured photo touching the right scan edge -> uniform left bed wins
    tex_edge = np.full((120, 160, 3), 105, dtype=np.uint8)
    tex_edge[:, 60:] = _textured_photo(120, 100, seed=19)
    cropped_tex = scan.crop_scanned_photo(tex_edge, pad_inset=0)
    assert cropped_tex.box[0] >= 55
    assert cropped_tex.box[2] >= 95

    # Brighter neutral photo (180) on a 150 bed is NOT trimmed by shadow-edge trimming
    bright_on_bed = np.full((200, 200, 3), 150, dtype=np.uint8)
    bright_on_bed[40:160, 40:160] = 180
    cropped_bright = scan.crop_scanned_photo(bright_on_bed, pad_inset=0)
    assert cropped_bright.image.shape[:2] == (120, 120)

    # Mid-grey streak (128) crossing dark top (30) and bright bottom (226) is still detected
    split_bg = np.full((160, 120, 3), 30, dtype=np.uint8)
    split_bg[80:, :] = 226
    split_bg[:, 60:62] = 128
    assert scan.find_streaks(split_bg) == [(60, 61)]


def test_rectify_photo_quad_warps_keystone_and_handles_full_frame() -> None:
    # Draw a bright white-bordered print tilted as a trapezoid on a dark wooden table
    h, w = 400, 500
    scene = np.full((h, w, 3), (45, 75, 115), dtype=np.uint8)
    true_quad = np.array([[60, 45], [440, 60], [465, 355], [35, 340]], dtype=np.int32)
    cv2.fillConvexPoly(scene, true_quad, (220, 215, 210))
    # Slightly noisy VLM corners (~4-6 px off): LSD should snap onto the exact print edges
    vlm_corners = {
        "tl": [round((60 - 4) / (w - 1) * 1000), round((45 + 5) / (h - 1) * 1000)],
        "tr": [round((440 + 4) / (w - 1) * 1000), round((60 - 4) / (h - 1) * 1000)],
        "br": [round((465 - 5) / (w - 1) * 1000), round((355 + 4) / (h - 1) * 1000)],
        "bl": [round((35 + 4) / (w - 1) * 1000), round((340 - 4) / (h - 1) * 1000)],
    }
    res = scan.rectify_photo_quad(scene, vlm_corners, snap_lsd=True, pad_inset=3)
    assert len(res.snapped_sides) >= 3
    # Rectified interior must be pure print (~215), with zero wooden table border (~75)
    assert float(res.image.mean()) > 205.0
    assert 370 <= res.image.shape[1] <= 440
    assert 275 <= res.image.shape[0] <= 315

    # Full-bleed corners [0..1000] leave image unchanged
    full = scan.rectify_photo_quad(scene, {"tl": [0, 0], "tr": [1000, 0], "br": [1000, 1000], "bl": [0, 1000]})
    assert full.image.shape == scene.shape
    assert full.snapped_sides == ()

    # snap_lsd=False still warps using the proposed corners directly
    nosnap = scan.rectify_photo_quad(scene, vlm_corners, snap_lsd=False, pad_inset=6)
    assert nosnap.snapped_sides == ()
    assert float(nosnap.image.mean()) > 195.0

    # Tiny area quad falls back cleanly to original image
    tiny = scan.rectify_photo_quad(scene, {"tl": [450, 450], "tr": [550, 450], "br": [550, 550], "bl": [450, 550]})
    assert tiny.image.shape == scene.shape

    # High-res image (>800px) preserves exact frame-flush boundaries without downscale rounding drift
    hi = np.full((1200, 1600, 3), 180, dtype=np.uint8)
    hi_res = scan.rectify_photo_quad(
        hi, {"tl": [0, 0], "tr": [900, 0], "br": [900, 1000], "bl": [0, 1000]}, snap_lsd=False, pad_inset=0
    )
    assert hi_res.corners[2][1] == pytest.approx(1199.0, abs=1e-3)
    assert hi_res.corners[3][1] == pytest.approx(1199.0, abs=1e-3)
    assert hi_res.confidence == 1.0

    # Extreme unsnapped skewed edge (e.g. hallucinated dark chair) is rejected and lowers confidence
    bogus = scan.rectify_photo_quad(
        hi, {"tl": [0, 0], "tr": [1000, 0], "br": [650, 1000], "bl": [0, 1000]}, snap_lsd=True, pad_inset=0
    )
    assert bogus.confidence < 0.75
    assert bogus.image.shape == hi.shape


def test_align_and_merge_diff_destriping_removes_subtle_orthogonal_bands() -> None:
    rng = np.random.default_rng(7)
    clean = np.full((240, 240, 3), 140, dtype=np.uint8)
    # Add rich corner landmarks so SIFT/ECC aligns cleanly, leaving a smooth central band to measure stripes
    cv2.circle(clean, (30, 30), 18, (40, 90, 210), -1)
    cv2.rectangle(clean, (190, 15), (225, 55), (210, 70, 50), -1)
    cv2.line(clean, (20, 210), (70, 185), (50, 190, 60), 4)
    cv2.putText(clean, "AB12", (155, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2)
    clean = np.clip(clean.astype(np.int16) + rng.integers(-2, 3, size=clean.shape), 0, 255).astype(np.uint8)

    # Scan A: subtle 7 DN wide vertical band (invisible to single-pass find_streaks)
    scan_a = clean.copy()
    scan_a[:, 115:123] = np.clip(scan_a[:, 115:123].astype(np.int16) - 7, 0, 255).astype(np.uint8)

    # Scan B: rotated 90 CW, with its own subtle 7 DN wide vertical band (which is horizontal in scan_a's frame!)
    scan_b = cv2.rotate(clean, cv2.ROTATE_90_CLOCKWISE)
    scan_b[:, 115:123] = np.clip(scan_b[:, 115:123].astype(np.int16) + 7, 0, 255).astype(np.uint8)

    empty = np.zeros((240, 240), dtype=np.uint8)
    merged_on = scan.align_and_merge_scans(
        scan_a, empty, scan_b, empty, refine_flow=False, crop_common=False, diff_destripe=True
    )
    merged_off = scan.align_and_merge_scans(
        scan_a, empty, scan_b, empty, refine_flow=False, crop_common=False, diff_destripe=False
    )
    assert merged_on.aligned is True
    # Measure residual band contrast in the smooth interior (away from corner landmarks)
    band_a_on = abs(float(merged_on.image[70:170, 115:123].mean()) - float(merged_on.image[70:170, 95:105].mean()))
    band_a_off = abs(float(merged_off.image[70:170, 115:123].mean()) - float(merged_off.image[70:170, 95:105].mean()))
    band_b_on = abs(float(merged_on.image[115:123, 70:170].mean()) - float(merged_on.image[95:105, 70:170].mean()))
    band_b_off = abs(float(merged_off.image[115:123, 70:170].mean()) - float(merged_off.image[95:105, 70:170].mean()))
    assert band_a_off > 2.5
    assert band_b_off > 2.5
    assert band_a_on < 1.0
    assert band_b_on < 1.0

    # Even diff_profile_window (e.g. 60) works without shape mismatch and handles grayscale + wide 12px bands
    gray_clean = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
    gray_a = gray_clean.copy()
    gray_a[:, 112:124] = np.clip(gray_a[:, 112:124].astype(np.int16) - 6, 0, 255).astype(np.uint8)
    gray_b = cv2.rotate(gray_clean, cv2.ROTATE_90_CLOCKWISE)
    gray_b[:, 112:124] = np.clip(gray_b[:, 112:124].astype(np.int16) + 6, 0, 255).astype(np.uint8)
    g_res = scan.align_and_merge_scans(
        gray_a, empty, gray_b, empty, refine_flow=False, crop_common=False, diff_profile_window=60
    )
    assert g_res.image.ndim == 2
    assert abs(float(g_res.image[70:170, 112:124].mean()) - float(g_res.image[70:170, 90:105].mean())) < 1.0

    # Clean rotated control with no bands produces zero inpainting and preserves interior mean
    ctrl = scan.align_and_merge_scans(
        clean, empty, cv2.rotate(clean, cv2.ROTATE_90_CLOCKWISE), empty, refine_flow=True, crop_common=False
    )
    assert ctrl.aligned is True
    assert ctrl.inpainted_pixels == 0
