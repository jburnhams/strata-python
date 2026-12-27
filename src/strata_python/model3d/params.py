"""Deterministic seeded random sampling and complexity tiers for procedural 3D generators.

Standard library only so both asset libraries and lightweight tooling can import it without extra dependencies."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Mapping, Sequence
from typing import Literal, TypeVar, cast

T = TypeVar("T")

ComplexityTier = Literal[1, 2, 3, 4, 5]

COMPLEXITY_NAMES: dict[ComplexityTier, str] = {
    1: "simple",
    2: "standard",
    3: "detailed",
    4: "ornate",
    5: "showcase",
}

_NAME_TO_TIER: dict[str, ComplexityTier] = {name: tier for tier, name in COMPLEXITY_NAMES.items()}


def parse_complexity(value: int | str) -> ComplexityTier:
    """Parse a complexity tier from `1..5` or its name (`simple`..`showcase`)."""
    if isinstance(value, bool):
        raise ValueError(f"Complexity must be 1..5 or a tier name, not {value!r}.")
    if isinstance(value, int):
        if 1 <= value <= 5:
            return cast("ComplexityTier", value)
        raise ValueError(f"Complexity must be between 1 and 5, not {value}.")
    text = value.strip().lower()
    if text in _NAME_TO_TIER:
        return _NAME_TO_TIER[text]
    if text.isdigit():
        num = int(text)
        if 1 <= num <= 5:
            return cast("ComplexityTier", num)
    valid = ", ".join(f"{k}={v}" for k, v in COMPLEXITY_NAMES.items())
    raise ValueError(f"Unknown complexity {value!r}; expected one of: {valid}.")


def _derive_seed(seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


class SeededRNG:
    """Deterministic pseudo-random stream with label-derived sub-streams.

    Using `fork(label)` keeps unrelated subsystems independent: adding a new random draw for chimneys never shifts
    the seed stream that chooses a building's roof style or wall colour."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self._rng = random.Random(self.seed)  # noqa: S311 - deterministic procedural generation, never security

    def fork(self, label: str) -> SeededRNG:
        """Return an independent child RNG derived deterministically from this seed and `label`."""
        return SeededRNG(_derive_seed(self.seed, label))

    def uniform(self, low: float, high: float) -> float:
        return self._rng.uniform(low, high)

    def randint(self, low: int, high: int) -> int:
        return self._rng.randint(low, high)

    def chance(self, probability: float) -> bool:
        if probability <= 0.0:
            return False
        if probability >= 1.0:
            return True
        return self._rng.random() < probability

    def choice(self, items: Sequence[T]) -> T:
        if not items:
            raise ValueError("Cannot choose from an empty sequence.")
        return self._rng.choice(items)

    def weighted(self, weights: Mapping[T, float]) -> T:
        """Choose a key with probability proportional to its positive weight."""
        positive = [(item, w) for item, w in weights.items() if w > 0.0]
        if not positive:
            raise ValueError("Cannot choose from weights with no positive entries.")
        keys = [item for item, _ in positive]
        vals = [w for _, w in positive]
        return self._rng.choices(keys, weights=vals, k=1)[0]

    def triangular(self, low: float, high: float, mode: float | None = None) -> float:
        return self._rng.triangular(low, high, mode)

    def normal_clamped(self, mean: float, stdev: float, low: float, high: float) -> float:
        """Sample a Gaussian value clamped to `[low, high]`."""
        if low > high:
            raise ValueError(f"Lower bound {low} exceeds upper bound {high}.")
        val = self._rng.gauss(mean, stdev)
        return max(low, min(high, val))

    def shuffle(self, items: Sequence[T]) -> list[T]:
        """Return a deterministically shuffled copy of `items`."""
        copy = list(items)
        self._rng.shuffle(copy)
        return copy
