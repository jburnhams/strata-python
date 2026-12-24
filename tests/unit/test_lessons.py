"""The lesson model: problems, the round-support row, coverage and the pack file."""

from dataclasses import replace
from pathlib import Path

import pytest

from strata_python.lessons import (
    Claim,
    Contrast,
    Example,
    Lesson,
    Pack,
    coverage,
    derive_all,
    detail_item,
    dump_pack,
    gap_item,
    json_schema,
    load_pack,
    order_item,
    pack_from_dict,
    pack_to_dict,
    problems,
    support,
    supports,
    transfer_item,
    true_false_item,
    validate,
)
from strata_python.readaloud import BLANK, CannotBuild, ReadAloudError, Sentence, encode

LESSON = Lesson(
    id="l1",
    title="What a seed needs",
    level="L0.4",
    sentences=(
        Sentence("s1", "A seed needs water to grow."),
        Sentence("s2", "A seed needs light to grow too."),
        Sentence("s3", "First the seed sprouts, then it grows leaves."),
    ),
    skill="science.biology.plants",
    claims=(
        Claim("c1", "needs", "A seed needs water.", "ks1-science", must_say=("needs water",), evidence=("s1",)),
        Claim("c2", "needs", "A seed needs light.", "ks1-science", must_say=("light",), evidence=("s2",)),
        Claim("c3", "before-after", "A seed sprouts before it has leaves.", "ks1-science", evidence=("s3",)),
    ),
    contrasts=(Contrast("c1", ("A seed needs sweets.",), misconception="plants.feed-on-sugar"),),
    examples=(Example("e1", "c1", "A bean needs water too."),),
)


def test_a_sound_lesson_has_no_problems_and_validates() -> None:
    assert problems(LESSON) == []
    assert validate(LESSON) is LESSON


def test_problems_name_what_is_wrong() -> None:
    bare = replace(LESSON, skill="", also=("a", "b", "c"), claims=())
    found = problems(bare)
    assert "a lesson names the one skill it credits" in found
    assert any("at most 2 secondary" in p for p in found)
    assert "a lesson needs at least one claim" in found
    assert any("sentence 's1' states no claim" in p for p in found)

    claim = Claim("c1", "needs", "x", " ", must_say=("sweets",), evidence=("s1", "nope"))
    found = problems(replace(LESSON, claims=(claim, replace(claim, id="c1")), skill="science.biology.plants"))
    assert "claim id 'c1' is used more than once" in found
    assert "claim 'c1': no source" in found
    assert "claim 'c1' evidence: no sentence 'nope'" in found
    assert "claim 'c1': its sentences do not say 'sweets'" in found

    nosentence = replace(LESSON, claims=(replace(LESSON.claims[0], evidence=()), *LESSON.claims[1:]))
    assert "claim 'c1': no sentence states it" in problems(nosentence)


def test_contrasts_and_examples_must_point_at_claims_and_differ() -> None:
    bad = replace(
        LESSON,
        contrasts=(Contrast("zz", ("a",)), Contrast("c1", ()), Contrast("c2", ("A seed needs light.",))),
        examples=(Example("e1", "zz", "x"), Example("e1", "c1", "y")),
    )
    found = problems(bad)
    assert "contrast: no claim 'zz'" in found
    assert "contrast on 'c1': one or two wrong versions, not 0" in found
    assert "contrast on 'c2': 'A seed needs light.' is the claim itself" in found
    assert "example 'e1': no claim 'zz'" in found
    assert "example id 'e1' is used more than once" in found
    assert any("also listed" in p for p in problems(replace(LESSON, also=("science.biology.plants",))))


def _steps_lesson() -> Lesson:
    steps = tuple(Claim(f"b{i}", "before-after", f"Step {i}.", "ks1-science", evidence=(f"s{i}",)) for i in (1, 2, 3))
    sentences = tuple(Sentence(f"s{i}", f"Step {i}.") for i in (1, 2, 3))
    return replace(LESSON, sentences=sentences, claims=steps, contrasts=(), examples=())


def test_before_after_claims_feed_order_and_every_reason_names_what_is_missing() -> None:
    lesson = _steps_lesson()
    assert supports(lesson, "order").ok
    by = {c.claim: c for c in coverage(lesson)}
    assert by["b1"].rounds == ("order",)  # no contrasts, so nothing the lesson did not say to offer
    assert "wrong version" in supports(lesson, "truefalse").reason
    assert "never shows" in supports(lesson, "transfer").reason
    assert "blank out" in supports(lesson, "gap").reason
    assert "needs a contrast" in supports(replace(lesson, claims=lesson.claims[:1]), "detail").reason
    assert "at least one claim" in supports(replace(lesson, claims=()), "detail").reason
    assert (
        "another claim"
        in supports(replace(LESSON, claims=(LESSON.claims[0],), sentences=LESSON.sentences[:1]), "gap").reason
    )


def test_items_are_the_story_rounds_items_derived_from_claims() -> None:
    d = detail_item(LESSON, "c1", seed=1)
    assert d.prompt == "Which did the lesson say?"
    assert {c.text for c in d.cards} >= {"A seed needs water.", "A seed needs sweets."}
    assert next(c for c in d.cards if c.id == "right").text == "A seed needs water."
    assert d.key == ("right",)
    assert d.evidence == ("s1",)
    assert detail_item(LESSON, "c1", seed=1) == d  # the same seed gives the same item

    assert true_false_item(LESSON, "c1").prompt == "A seed needs water."
    assert true_false_item(LESSON, "c1", truth=False).prompt == "A seed needs sweets."
    assert true_false_item(LESSON, "c1", truth=False).key is False

    g = gap_item(LESSON, "c1")
    assert g.prompt == f"Which word was missing? A seed {BLANK} to grow."
    assert [c.text for c in g.cards] == ["needs water", "light"]

    t = transfer_item(LESSON, "c1")
    assert t.prompt == "A bean needs water too. Which did the lesson say that shows?"
    assert t.key == ("right",)
    assert next(c for c in t.cards if c.id == "right").text == "A seed needs water."  # the answer follows the example
    with pytest.raises(CannotBuild, match="tell the example from"):
        transfer_item(replace(LESSON, claims=LESSON.claims[:1], contrasts=()), "c1")

    steps = order_item(_steps_lesson(), seed=3)
    assert steps.key == ("b1", "b2", "b3")
    assert [c.id for c in steps.cards] != ["b1", "b2", "b3"]

    with pytest.raises(CannotBuild, match="no claim"):
        detail_item(LESSON, "zz")


def test_derive_all_builds_every_item_a_lesson_can_make() -> None:
    made = derive_all(LESSON)
    assert sorted(made) == ["detail", "gap", "transfer", "truefalse"]
    assert [i.evidence for i in made["gap"]] == [("s1",), ("s2",)]
    assert [i.key for i in made["transfer"]] == [("right",)]
    assert [i.key for i in made["truefalse"]] == [True, False]
    assert "order" in derive_all(_steps_lesson())
    assert derive_all(replace(LESSON, claims=())) == {}


def test_a_repeated_secondary_skill_is_a_problem() -> None:
    assert "secondary skill 'x' is listed more than once" in problems(replace(LESSON, also=("x", "x")))


def test_blank_required_content_is_a_problem() -> None:
    blank = replace(
        LESSON,
        claims=(replace(LESSON.claims[0], text=" ", must_say=("",)), *LESSON.claims[1:]),
        contrasts=(Contrast("c1", ("",)),),
        examples=(Example("e1", "c1", ""),),
    )
    found = problems(blank)
    assert "claim 'c1': no text" in found
    assert "claim 'c1': a blank must_say phrase" in found
    assert "contrast on 'c1': a blank wrong version" in found
    assert "example 'e1': no text" in found


def test_a_nested_record_that_is_not_its_dataclass_is_reported_not_crashed() -> None:
    (only,) = problems(replace(LESSON, claims=(encode(LESSON.claims[0]),)))  # type: ignore[arg-type]
    assert "wrong type" in only


def test_a_field_of_the_wrong_type_is_reported_alone() -> None:
    wrong = replace(LESSON, skill=3)  # type: ignore[arg-type]
    (only,) = problems(wrong)
    assert "lesson.skill" in only


def test_support_names_the_one_thing_a_round_lacks() -> None:
    row = support(LESSON)
    assert row == {"detail": True, "truefalse": True, "gap": True, "order": False, "transfer": True}
    assert "three or more" in supports(LESSON, "order").reason
    with pytest.raises(ValueError, match="unknown round kind"):
        supports(LESSON, "nope")


def test_coverage_wants_two_ways_and_one_on_a_new_example() -> None:
    by = {c.claim: c for c in coverage(LESSON)}
    assert by["c1"].rounds == ("detail", "gap", "transfer", "truefalse")
    assert by["c1"].held_out == ("transfer",)
    assert by["c1"].problem == ""
    assert by["c2"].held_out == ()
    assert by["c2"].problem == "no held-out round asks it of an example the lesson never showed"
    assert by["c3"].problem == "tested by fewer than two round types"
    assert coverage(replace(LESSON, claims=(), sentences=LESSON.sentences)) == ()


def test_the_pack_round_trips_and_refuses_what_does_not_fit(tmp_path: Path) -> None:
    pack = Pack((LESSON,))
    path = tmp_path / "lessons.json"
    dump_pack(pack, path)
    assert load_pack(path) == pack
    assert pack_from_dict(pack_to_dict(pack)) == pack

    with pytest.raises(ReadAloudError, match=r"written as \.json"):
        dump_pack(pack, tmp_path / "lessons.toml")
    with pytest.raises(ReadAloudError, match="version"):
        pack_from_dict({**pack_to_dict(pack), "version": 9})
    with pytest.raises(ReadAloudError, match="used more than once"):
        pack_from_dict(pack_to_dict(Pack((LESSON, LESSON))))
    with pytest.raises(ReadAloudError, match="no source"):
        dump_pack(Pack((replace(LESSON, claims=(replace(LESSON.claims[0], source=""), *LESSON.claims[1:])),)), path)
    with pytest.raises(ReadAloudError, match="unknown field"):
        pack_from_dict({"lessons": [{**pack_to_dict(pack)["lessons"][0], "claimz": []}]})

    schema = json_schema()
    assert schema["properties"]["version"] == {"const": 1}
    assert "claims" in schema["properties"]["lessons"]["items"]["properties"]


def test_a_toml_pack_loads(tmp_path: Path) -> None:
    p = tmp_path / "l.toml"
    p.write_text(
        'version = 1\n[[lessons]]\nid = "l"\ntitle = "t"\nlevel = "L0.1"\nskill = "s"\n'
        '[[lessons.sentences]]\nid = "s1"\ntext = "Water is wet."\n'
        '[[lessons.claims]]\nid = "c1"\nkind = "property"\ntext = "Water is wet."\nsource = "x"\nevidence = ["s1"]\n',
        encoding="utf-8",
    )
    assert load_pack(p).lessons[0].claims[0].id == "c1"


def test_a_gap_blanks_every_copy_of_the_phrase_and_an_order_item_lists_each_sentence_once() -> None:
    twice = replace(
        LESSON,
        sentences=(Sentence("s1", "Water helps a seed."), Sentence("s2", "Water is wet."), *LESSON.sentences[2:]),
        claims=(
            replace(LESSON.claims[0], must_say=("water",), evidence=("s1", "s2")),
            *LESSON.claims[1:],
        ),
    )
    prompt = gap_item(twice, "c1").prompt
    assert prompt == f"Which word was missing? {BLANK} helps a seed. {BLANK} is wet."
    assert "ater" not in prompt.replace("Which word", "")

    one_sentence = tuple(
        Claim(f"b{i}", "before-after", f"Step {i}.", "ks1-science", evidence=("s1",)) for i in (1, 2, 3)
    )
    both = replace(_steps_lesson(), claims=one_sentence)
    assert order_item(both).evidence == ("s1",)


def test_only_the_steps_an_order_item_keeps_count_as_tested_in_order() -> None:
    five = tuple(Claim(f"b{i}", "before-after", f"Step {i}.", "ks1-science", evidence=(f"s{i}",)) for i in range(1, 6))
    lesson = replace(
        _steps_lesson(), sentences=tuple(Sentence(f"s{i}", f"Step {i}.") for i in range(1, 6)), claims=five
    )
    by = {c.claim: c.rounds for c in coverage(lesson)}
    assert "order" in by["b4"]
    assert "order" not in by["b5"]


def test_a_wrong_version_that_is_another_claim_is_never_keyed_false() -> None:
    clash = replace(LESSON, contrasts=(Contrast("c1", ("A seed needs light.",)),))
    with pytest.raises(CannotBuild, match="wrong version"):
        true_false_item(clash, "c1", truth=False)


def test_a_clashing_wrong_version_is_skipped_for_the_next_usable_one() -> None:
    both = replace(LESSON, contrasts=(Contrast("c1", ("A seed needs light.", "A seed needs sweets.")),))
    item = true_false_item(both, "c1", truth=False)
    assert item.prompt == "A seed needs sweets."
    assert item.key is False


def test_a_detail_item_never_offers_another_sentence_the_lesson_said() -> None:
    said = {s.text for s in LESSON.sentences} | {c.text for c in LESSON.claims}
    for claim in LESSON.claims:
        for seed in range(5):
            try:
                item = detail_item(LESSON, claim.id, seed=seed)
            except CannotBuild:
                continue
            assert [c.text for c in item.cards if c.text in said] == [claim.text]
