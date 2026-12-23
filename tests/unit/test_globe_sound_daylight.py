import pytest

from strata_python import geography as g
from strata_python import science as s
from strata_python import sound_desk as d


@pytest.mark.parametrize(
    ("name", "at"),
    [
        ("pacific", (0, -150)),
        ("pacific", (0, 210)),
        ("atlantic", (0, -25)),
        ("indian", (-20, 80)),
        ("arctic", (88, 0)),
        ("southern", (-61, 100)),
        ("north_sea", (56, 3)),
        ("irish_sea", (53.8, -5)),
        ("english_channel", (50.1, -1)),
    ],
)
def test_water_is_found(name: str, at: g.Place) -> None:
    assert g.check_water(name, at).correct


def test_wrong_water_and_land() -> None:
    assert set(g.water_names()) >= {"arctic", "atlantic", "pacific", "indian", "southern"}
    assert g.check_water("indian", (0, -150)).reason == "other_water"
    assert g.check_water("pacific", (23, 10)).reason == "not_water"
    with pytest.raises(ValueError, match="no water"):
        g.is_in_water("loch", (0, 0))
    with pytest.raises(ValueError, match="not a place"):
        g.is_in_water("pacific", (91, 0))


def test_belts() -> None:
    assert g.check_belts([(5, 20)], [(80, 0), (-75, 40)]).correct
    assert g.check_belts([(50, 20)], [(80, 0), (-75, 40)]).reason == "warm_not_tropical"
    assert g.check_belts([(0, 0)], [(80, 0), (75, 40)]).reason == "one_pole_only"
    assert g.check_belts([(0, 0)], [(10, 0), (-10, 40)]).reason == "cold_not_polar"
    assert g.check_belts([], []).reason == "unfinished"


def test_route() -> None:
    way: list[g.Place] = [(-15, -85), (-57, -67), (-38, 10)]
    oceans = ["pacific", "atlantic"]
    assert g.check_route(way, way, oceans, oceans).correct
    assert g.check_route(way[::-1], way, oceans, oceans).reason == "off_route"
    assert g.check_route(way, way, oceans[::-1], oceans).reason == "wrong_oceans"
    assert g.distance_degrees((0, 179), (0, -179)) == pytest.approx(2)
    with pytest.raises(ValueError, match="needs"):
        g.check_route(way, [], oceans, oceans)


def test_mix() -> None:
    heard = d.Mix(160, 0.2)
    assert d.check_mix(d.Mix(170, 0.25), heard).correct
    assert d.check_mix(d.Mix(100, 0.2), heard).reason == "tempo"
    assert d.check_mix(d.Mix(160, 0.8), heard).reason == "volume"
    assert d.check_mix(d.Mix(100, 0), heard).reason == "both"
    with pytest.raises(ValueError, match="tempo"):
        d.check_mix(d.Mix(0, 0.2), heard)
    with pytest.raises(ValueError, match="volume"):
        d.check_mix(d.Mix(100, 2), heard)


def test_remix() -> None:
    before = d.Mix(160, 0.2)
    assert d.check_remix(d.Mix(100, 0.2), before, "slower").correct
    assert d.check_remix(d.Mix(160, 0.6), before, "louder").correct
    assert d.check_remix(d.Mix(160, 0.2), before, "slower").reason == "unchanged"
    assert d.check_remix(d.Mix(200, 0.2), before, "slower").reason == "wrong_way"
    assert d.check_remix(d.Mix(160, 0.05), before, "louder").reason == "wrong_way"
    assert d.check_remix(d.Mix(100, 0.8), before, "slower").reason == "also_changed"
    assert d.check_remix(d.Mix(200, 0.2), before, "faster").correct
    assert d.check_remix(d.Mix(160, 0.05), before, "quieter").correct


def test_daylight() -> None:
    assert s.declination(90) == pytest.approx(23.4)
    assert s.day_length(0, 90) == pytest.approx(12)
    assert s.day_length(80, 90) == 24
    assert [s.longer_day(p) for p in (0, 90, 180, 270)] == ["same", "north", "same", "south"]
    assert s.check_daylight({90: "north", 270: "south"}).correct
    assert s.check_daylight({90: "south", 270: "north"}).reason == "swapped"
    assert s.check_daylight({90: "north", 270: "north"}).score == 0.5
    assert s.check_daylight({}).reason == "unfinished"
