"""Monotone cubic (Fritsch-Carlson PCHIP) interpolation helper shared by `film_looks` and `effects.camera`."""

from __future__ import annotations

from collections.abc import Callable, Sequence


def _end(h0: float, h1: float, d0: float, d1: float) -> float:
    m = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if m * d0 <= 0.0:
        return 0.0
    if d0 * d1 <= 0.0 and abs(m) > 3.0 * abs(d0):
        return 3.0 * d0
    return m


def pchip(xs: Sequence[float], ys: Sequence[float]) -> Callable[[float], float]:
    """Return a monotone cubic interpolator through `(xs, ys)` with no overshoot between knots."""
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    if n == 2:
        m = [d[0], d[0]]
    else:
        for i in range(1, n - 1):
            if d[i - 1] * d[i] > 0.0:
                w1, w2 = 2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
        m[0] = _end(h[0], h[1], d[0], d[1])
        m[-1] = _end(h[-1], h[-2], d[-1], d[-2])

    def at(x: float) -> float:
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        i = max(k for k in range(n - 1) if xs[k] <= x)
        u = (x - xs[i]) / h[i]
        u2, u3 = u * u, u * u * u
        return (
            (2.0 * u3 - 3.0 * u2 + 1.0) * ys[i]
            + (u3 - 2.0 * u2 + u) * h[i] * m[i]
            + (-2.0 * u3 + 3.0 * u2) * ys[i + 1]
            + (u3 - u2) * h[i] * m[i + 1]
        )

    return at
