import pytest

from strata_python import tags


@pytest.mark.parametrize(
    ("text", "key"),
    [
        ("Dinosaurs", "dinosaur"),
        ("dinosaur", "dinosaur"),
        ("The Dinosaurs!", "dinosaur"),
        ("Café  Society", "cafe-society"),
        ("Rock & Roll", "rock-and-roll"),
        ("Don\N{RIGHT SINGLE QUOTATION MARK}t Panic", "dont-panic"),
        ("Stories", "story"),
        ("Churches", "church"),
        ("Glass", "glass"),
        ("News", "news"),
        ("Lens", "lens"),
        ("Series", "series"),
        ("Bus", "bus"),
        ("Analysis", "analysis"),
        ("The", "the"),
        ("Cats", "cat"),
        ("Gas", "gas"),
        ("Christmas", "christmas"),
    ],
)
def test_fold(text, key):
    assert tags.fold(text) == key


def test_fold_refuses_an_empty_tag():
    with pytest.raises(tags.BadTag, match="no letters or digits"):
        tags.fold(" !! ")


def test_display_tidies_spaces_only():
    assert tags.display("  Paw   Patrol ") == "Paw Patrol"


def test_type_slug_and_parse_ref():
    assert tags.type_slug("Franchise or universe") == "franchise-or-universe"
    with pytest.raises(tags.BadTag, match="start with a letter"):
        tags.type_slug("123")
    assert tags.type_slug("x" * 32) == "x" * 32
    for long in (
        "x" * 32 + " one",
        "a" * 31 + " b c",
    ):  # too long: refused, not cut (a cut could join two types or end on a dash)
        with pytest.raises(tags.BadTag, match="too long"):
            tags.type_slug(long)
    assert tags.parse_ref("occasion:christmas") == ("occasion", "christmas")
    for bad in ("christmas", "Occasion:x", "occasion:", "occasion:Not Folded"):
        with pytest.raises(tags.BadTag, match="type:value"):
            tags.parse_ref(bad)


def test_colour_slot_stays_in_range_and_spreads_new_types():
    assert tags.colour_slot(None, 3) == 3
    assert tags.colour_slot(None, 11) == 3
    assert tags.colour_slot(9) == 1


def test_aliases_follow_chains_and_keep_the_first_spelling():
    a = tags.Aliases({"occasion": {"Xmas": "Christmas", "Christmas Day": "xmas"}})
    assert a.resolve("occasion", "Xmas") == tags.TagRef("occasion", "christmas", "christmas")
    assert a.key("occasion", "christmas day") == "christmas"
    assert a.resolve("occasion", "  Halloween ") == tags.TagRef("occasion", "halloween", "Halloween")
    assert a.key("theme", "xmas") == "xmas"  # another type's aliases do not apply
    assert str(a.resolve("occasion", "Xmas")) == "occasion:christmas"
    assert tags.Aliases().key("x", "Cats") == "cat"


def test_a_loop_of_aliases_is_refused():
    with pytest.raises(tags.BadTag, match="loop"):
        tags.Aliases({"t": {"a": "b", "b": "a"}})


def test_answer_models_check_the_colour():
    assert tags.TagTypeOut(type="theme", name="Theme", colour=2, values=3).values == 3
    with pytest.raises(ValueError, match="less than"):
        tags.TagOut(type="theme", key="x", name="X", colour=tags.COLOURS)
    v = tags.TagValueOut(type="theme", key="x", name="X", colour=0, items=2)
    assert v.thumbnail is None
    assert v.thumbnail_item is None
