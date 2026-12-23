import pytest

from strata_python import science as sc

PARTS: dict[str, sc.PartKind] = {"c": "cell", "l": "lamp", "s": "switch"}
LOOP = [("c.a", "s.a"), ("s.b", "l.a"), ("l.b", "c.b")]


def test_switch_works_the_lamp() -> None:
    assert sc.circuit_state(sc.Circuit(PARTS, LOOP)).lit == frozenset()
    assert sc.circuit_state(sc.Circuit(PARTS, LOOP, ["s"])).lit == {"l"}
    assert sc.check_switch(sc.Circuit(PARTS, LOOP), "s", "l").correct
    assert sc.check_prediction_of_lamps(sc.Circuit(PARTS, LOOP, ["s"]), {"l": True}).correct
    assert sc.check_prediction_of_lamps(sc.Circuit(PARTS, LOOP, ["s"]), {"l": False}).reason == "opposite"


def test_a_lead_off_keeps_it_dark_whatever_the_switch() -> None:
    broken = sc.Circuit(PARTS, LOOP[:2], ["s"])
    assert sc.check_lamps(broken, ["l"]).reason == "open"
    assert sc.check_switch(broken, "s", "l").reason == "open"


def test_short_bypass_and_extra() -> None:
    assert sc.circuit_state(sc.Circuit(PARTS, [*LOOP, ("c.a", "c.b")])).short
    assert sc.check_lamps(sc.Circuit(PARTS, [("c.a", "c.b")]), ["l"]).reason == "short"
    around = [("c.a", "l.a"), ("l.b", "c.b")]
    assert sc.check_switch(sc.Circuit(PARTS, around), "s", "l").reason == "bypassed"
    across = sc.Circuit(PARTS, [*LOOP, ("l.a", "l.b")], ["s"])
    assert sc.circuit_state(across).short  # the lamp is wired out, so nothing is left between the ends
    two: dict[str, sc.PartKind] = {"c": "cell", "l": "lamp", "m": "lamp"}
    both = sc.Circuit(two, [("c.a", "l.a"), ("l.b", "c.b"), ("c.a", "m.a"), ("m.b", "c.b")])
    assert sc.circuit_state(both).lit == {"l", "m"}
    assert sc.check_lamps(both, ["l"]).reason == "extra"
    series = sc.Circuit(two, [("c.a", "l.a"), ("l.b", "m.a"), ("m.b", "c.b")])
    assert sc.check_lamps(series, ["l", "m"]).correct


@pytest.mark.parametrize(
    "circuit",
    [
        sc.Circuit({"l": "lamp"}, []),
        sc.Circuit(PARTS, [("c.a", "x.a")]),
        sc.Circuit(PARTS, [], ["l"]),
        sc.Circuit({str(i): "lamp" for i in range(13)}, []),
    ],
)
def test_bad_bench(circuit: sc.Circuit) -> None:
    with pytest.raises(ValueError, match=r"at most|one cell|terminal|switch"):
        sc.circuit_state(circuit)


def test_bad_circuit_questions() -> None:
    with pytest.raises(ValueError, match="predictions"):
        sc.check_prediction_of_lamps(sc.Circuit(PARTS, []), {})
    with pytest.raises(ValueError, match="wanted lamps"):
        sc.check_lamps(sc.Circuit(PARTS, []), ["s"])
    with pytest.raises(ValueError, match="switch and a lamp"):
        sc.check_switch(sc.Circuit(PARTS, []), "l", "s")


WEB = [("grass", "rabbit"), ("rabbit", "fox"), ("grass", "mouse"), ("mouse", "owl"), ("mouse", "fox")]


def test_arrows() -> None:
    assert sc.check_arrows(WEB, WEB).correct
    assert sc.check_arrows(WEB[:2], WEB).reason == "missing"
    assert sc.check_arrows([("rabbit", "grass"), *WEB[1:]], WEB).reason == "reversed"
    assert sc.check_arrows([*WEB, ("grass", "owl")], WEB).reason == "extra"
    with pytest.raises(ValueError, match="needs arrows"):
        sc.check_arrows([], [])


def test_effects() -> None:
    assert sc.effect(WEB, "grass", "more", "rabbit") == "more"
    assert sc.effect(WEB, "fox", "more", "rabbit") == "fewer"
    assert sc.effect(WEB, "fox", "fewer", "grass") == "same"
    assert sc.effect(WEB, "fox", "fewer", "grass", steps=2) == "fewer"
    # a reaches c directly (more of c) and through b and d, who eats c (fewer of c).
    diamond = [("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")]
    assert sc.effect(diamond, "a", "more", "c", steps=3) == "competing"
    assert sc.check_effect("more", "more").correct
    assert sc.check_effect("more", "fewer").reason == "opposite"
    assert sc.check_effect("same", "fewer").reason is None
    with pytest.raises(ValueError, match="another population"):
        sc.effect(WEB, "fox", "more", "fox")
    with pytest.raises(ValueError, match="steps"):
        sc.effect(WEB, "fox", "more", "owl", steps=0)


CARDS = [
    sc.Specimen("robin", ["animal", "feathers"], "robin"),
    sc.Specimen("cat", ["animal"], "cat"),
    sc.Specimen("daisy", [], "daisy"),
]
KEY = {
    "ask": "animal",
    "yes": {"ask": "feathers", "yes": {"name": "robin"}, "no": {"name": "cat"}},
    "no": {"name": "daisy"},
}


def test_key() -> None:
    assert sc.check_key(KEY, CARDS).correct
    assert sc.place_in_key(KEY, CARDS[0]) == ((True, True), "robin")
    lumped = {"ask": "animal", "yes": {"name": "cat"}, "no": {"name": "daisy"}}
    assert sc.check_key(lumped, CARDS).reason == "unlike_together"
    assert sc.check_key({"ask": "animal", "no": {"name": "daisy"}}, CARDS).reason == "unfinished"
    assert sc.check_key({"name": ""}, CARDS).reason == "unfinished"
    swapped = {**KEY, "no": {"name": "cat"}}
    assert sc.check_key(swapped, CARDS).reason == "misnamed"
    with pytest.raises(ValueError, match="needs specimens"):
        sc.check_key(KEY, [])
    deep: dict[str, object] = {"ask": "animal"}
    deep["yes"] = deep
    with pytest.raises(ValueError, match="too deep"):
        sc.check_key(deep, CARDS[:1])


def test_particles() -> None:
    assert sc.check_particles(sc.PARTICLE_STATES["liquid"], "liquid").correct
    assert sc.check_particles(sc.PARTICLE_STATES["gas"], "solid").reason == "like_gas"
    half = sc.check_particles(sc.Particles("apart", "pattern", "vibrate"), "solid")
    assert (half.reason, half.score) == (None, pytest.approx(2 / 3))
    assert sc.check_particle_change(["arrangement", "motion"], "solid", "liquid").correct
    assert sc.check_particle_change(["motion"], "solid", "liquid").reason == "missed"
    assert sc.check_particle_change(["spacing"], "solid", "liquid").reason == "extra"
    with pytest.raises(ValueError, match="one state to another"):
        sc.check_particle_change([], "gas", "gas")
    with pytest.raises(ValueError, match="settings are"):
        sc.check_particle_change(["colour"], "solid", "gas")
