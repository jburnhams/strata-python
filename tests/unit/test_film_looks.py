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
