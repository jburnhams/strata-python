import pytest

from strata_python.model3d.params import COMPLEXITY_NAMES, SeededRNG, parse_complexity


def test_parse_complexity_accepts_tiers_and_names() -> None:
    for tier, name in COMPLEXITY_NAMES.items():
        assert parse_complexity(tier) == tier
        assert parse_complexity(str(tier)) == tier
        assert parse_complexity(name) == tier
        assert parse_complexity(f"  {name.upper()} ") == tier
    for bad in (0, 6, -1, "mega", "", True, False):
        with pytest.raises(ValueError, match=r"Complexity|complexity"):
            parse_complexity(bad)  # type: ignore[arg-type]


def test_seeded_rng_is_deterministic_and_forks_independently() -> None:
    a = SeededRNG(42)
    b = SeededRNG(42)
    assert a.fork("roof").uniform(0, 1) == b.fork("roof").uniform(0, 1)
    assert a.fork("roof").uniform(0, 1) != a.fork("walls").uniform(0, 1)
    assert a.randint(1, 10) == b.randint(1, 10)
    assert a.triangular(1.0, 5.0, 2.0) == b.triangular(1.0, 5.0, 2.0)
    assert a.shuffle([1, 2, 3, 4]) == b.shuffle([1, 2, 3, 4])
    assert a.chance(0.0) is False
    assert a.chance(1.0) is True
    assert isinstance(a.chance(0.5), bool)
    assert a.choice(["x", "y", "z"]) == b.choice(["x", "y", "z"])
    assert a.weighted({"a": 0.0, "b": 3.0}) == "b"
    n = a.normal_clamped(5.0, 20.0, 4.0, 6.0)
    assert 4.0 <= n <= 6.0


def test_seeded_rng_rejects_invalid_inputs() -> None:
    rng = SeededRNG(7)
    with pytest.raises(ValueError, match="empty"):
        rng.choice([])
    with pytest.raises(ValueError, match="positive"):
        rng.weighted({"a": 0.0, "b": -1.0})
    with pytest.raises(ValueError, match="Lower bound"):
        rng.normal_clamped(0.0, 1.0, 5.0, 1.0)
