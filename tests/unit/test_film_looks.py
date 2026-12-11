"""Unit tests for strata_python.film_looks: OKLab/OKLCh conversions, gamut bisection, and analytic film looks."""

from __future__ import annotations

import pytest

from strata_python import film_looks


def test_oklab_roundtrip_and_gamut_bisection() -> None:
    for rgb in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.5), (0.8, 0.2, 0.3), (0.1, 0.7, 0.9)]:
        L, a, b = film_looks.srgb_to_oklab(rgb)
        out = film_looks.oklab_to_srgb(L, a, b)
        for c0, c1 in zip(rgb, out, strict=True):
            assert c1 == pytest.approx(c0, abs=1e-4)

    # Extreme out-of-gamut chroma stays cleanly inside [0, 1]
    clamped = film_looks.oklab_to_srgb(0.6, 0.9, -0.9)
    assert all(0.0 <= c <= 1.0 for c in clamped)


@pytest.mark.parametrize("name", sorted(film_looks.LOOKS))
def test_every_look_keeps_neutrals_neutral_and_stays_in_gamut(name: str) -> None:
    fn = film_looks.LOOKS[name]
    prev_y = -1.0
    for step in range(11):
        v = step / 10.0
        r, g, b = fn((v, v, v))
        assert 0.0 <= r <= 1.0
        assert r == pytest.approx(g, abs=1e-3)
        assert g == pytest.approx(b, abs=1e-3)
        assert r >= prev_y - 1e-4  # monotonic tone curve
        prev_y = r

    # Saturated primaries stay in [0, 1]
    for sample in [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.9, 0.7, 0.55)]:
        out = fn(sample)
        assert all(0.0 <= c <= 1.0 for c in out)


def test_looks_match_documented_tone_curves_and_hue_shifts() -> None:
    import math

    # family_film_print lifts black to ~0.03 while reversal stays near 0.005
    assert film_looks.family_film_print((0.0, 0.0, 0.0))[0] == pytest.approx(0.03, abs=0.005)
    assert film_looks.family_film_reversal((0.0, 0.0, 0.0))[0] == pytest.approx(0.005, abs=0.005)

    # 40 -> 60 IRE midtone slopes distinguish the looks from identity
    for fn, expected_slope in (
        (film_looks.family_film_cinema, 1.25),
        (film_looks.family_film_reversal, 1.325),
        (film_looks.family_film_print, 1.05),
        (film_looks.modern_documentary, 1.10),
    ):
        y40 = fn((0.40, 0.40, 0.40))[0]
        y60 = fn((0.60, 0.60, 0.60))[0]
        assert (y60 - y40) / 0.20 == pytest.approx(expected_slope, abs=0.06)

    # Reversal rotates foliage negative (toward yellow-green) and cyan-blue positive; documentary leaves both alone
    def hue(rgb: film_looks.RGB) -> float:
        _, a, b = film_looks.srgb_to_oklab(rgb)
        return math.degrees(math.atan2(b, a)) % 360.0

    foliage = (0.25, 0.55, 0.25)
    cyan_blue = (0.15, 0.45, 0.75)
    h_f0, h_b0 = hue(foliage), hue(cyan_blue)
    df_rev = (hue(film_looks.family_film_reversal(foliage)) - h_f0 + 180.0) % 360.0 - 180.0
    db_rev = (hue(film_looks.family_film_reversal(cyan_blue)) - h_b0 + 180.0) % 360.0 - 180.0
    assert -12.0 <= df_rev < -1.0
    assert 1.0 < db_rev <= 8.0
    df_doc = (hue(film_looks.modern_documentary(foliage)) - h_f0 + 180.0) % 360.0 - 180.0
    assert abs(df_doc) < 0.5
