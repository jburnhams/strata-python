"""strata_python.stories.rounds: items derived from one example story, one test per round type, the matrix and its
check, and the answer checks in exercises that judge them."""

from __future__ import annotations

from dataclasses import replace

import pytest

from strata_python.exercises import check_order, check_pairs, check_route, check_scene
from strata_python.stories import (
    Choice,
    Entity,
    Event,
    Fact,
    Hook,
    Quantity,
    Question,
    Relation,
    Seed,
    Sentence,
    Story,
    problems,
)
from strata_python.stories.rounds import (
    ROUND_TYPES,
    CannotBuild,
    RoundType,
    affordances,
    cause_item,
    change_item,
    check_matrix,
    clue_item,
    compare_item,
    count_item,
    coverage,
    derive_all,
    difference_item,
    first_item,
    fix_item,
    gap_item,
    hook_skills,
    matrix,
    order_item,
    ordinal_item,
    problem_fix_item,
    route_item,
    scene_item,
    sum_item,
    true_false_item,
    who_item,
)

TEXT = [
    "Mia and Tom went to the park.",
    "Mia put the ball on the bench.",
    "It rained, so they ran to the cafe.",
    "Tom had three cakes and Mia had two cakes.",
    "Then they went home.",
]
STORY = Story(
    "park",
    "The park",
    "early",
    tuple(Sentence(f"s{i}", t) for i, t in enumerate(TEXT, 1)),
    entities=(
        Entity("mia", "character", "Mia"),
        Entity("tom", "character", "Tom"),
        Entity("ball", "object", "ball", picture="ball.png"),
        Entity("bench", "place", "bench"),
        Entity("park", "place", "park"),
        Entity("cafe", "place", "cafe"),
        Entity("home", "place", "home"),
        Entity("cakes", "object", "cakes"),
        Entity("bag", "object", "bag"),
    ),
    events=(
        Event("e1", "went to", "s1", actor="mia", place="park", caption="Mia goes to the park"),
        Event("e2", "put", "s2", actor="mia", object="ball", place="park"),
        Event("e3", "rained", "s3", place="cafe"),
        Event("e4", "ran", "s3", actor="tom", place="cafe"),  # the same sentence as e3: not a second card
        Event("e5", "went", "s5", actor="tom", place="home"),
    ),
    relations=(
        Relation("r1", "position", "ball", "bench", detail="on"),
        Relation("r2", "contains", "cakes", "bag"),
        Relation("r3", "cause", "e3", "e5"),
        Relation("r4", "cause", "e1", "e2"),
        Relation("r5", "fix", "e3", "e5"),  # the rain (a problem) and going home (what they did)
        Relation("r6", "change", "ball", "e2", detail="three>two"),
    ),
    quantities=(
        Quantity("q1", "count", "cakes", 3, sentence="s4"),
        Quantity("q2", "count", "ball", 2, sentence="s4"),
        Quantity("q3", "count", "cakes", 2, sentence="s4"),
        Quantity("q4", "count", "bag", 5, sentence="s4"),
    ),
    facts=(Fact("f1", "where", "The ball is on the bench.", must_say=("bench",), evidence=("s2",)),),
    seeds=(Seed("f1", ("table",)),),
)


def test_the_example_story_is_a_valid_story() -> None:
    assert problems(STORY) == []


def test_order_cards_are_shuffled_and_keyed_in_story_order() -> None:
    item = order_item(STORY, seed=3)
    assert item.key == ("e1", "e2", "e3", "e5")  # e4 shares a sentence with e3
    assert sorted(c.id for c in item.cards) == sorted(item.key)
    assert tuple(c.id for c in item.cards) != item.key
    assert item.evidence == ("s1", "s2", "s3", "s5")
    assert order_item(STORY, seed=3) == item  # the same seed gives the same item
    assert check_order(list(item.key), item.key).correct
    assert next(c for c in item.cards if c.id == "e1").text == "Mia goes to the park"


def test_which_first_asks_the_earliest_against_the_latest() -> None:
    item = first_item(STORY)
    assert item.key == ("e1",)
    assert {c.id for c in item.cards} == {"e1", "e5"}
    assert item.evidence == ("s1", "s5")


def test_scene_board_places_things_where_the_story_put_them() -> None:
    item = scene_item(STORY)
    assert item.key == {"ball": "bench", "cakes": "bag"}
    assert {t.id for t in item.targets} == {"bench", "bag"}
    assert check_scene([("ball", "bag"), ("ball", "bench"), ("cakes", "bag")], item.key).correct  # the last move counts


def test_route_visits_the_places_in_order() -> None:
    item = route_item(STORY)
    assert item.key == ("park", "cafe", "home")
    assert check_route(["park", "park", "cafe", "home"], item.key).correct


def test_counts_and_comparisons() -> None:
    counted = count_item(STORY)
    assert counted.key == 2  # the cakes are counted twice, so "how many cakes" has no one answer
    assert "ball" in counted.prompt
    assert {c.text for c in counted.cards} >= {"2"}
    assert all(int(c.text) >= 0 for c in counted.cards)
    assert counted.evidence == ("s4",)
    more = compare_item(STORY)
    assert more.key == ("cakes",)


def test_who_did_it_names_the_actor_among_the_characters() -> None:
    item = who_item(STORY)
    assert item.key == ("mia",)
    assert item.prompt == "Who went to?"
    assert {c.id for c in item.cards} == {"mia", "tom"}


def test_cause_pairs_match_cause_to_effect() -> None:
    item = cause_item(STORY, seed=1)
    assert set(item.key) == {("e3", "e5"), ("e1", "e2")}
    assert check_pairs({("e1", "e2"), ("e3", "e5")}, item.key).correct
    assert set(item.evidence) == {"s1", "s2", "s3", "s5"}


def test_true_false_swaps_the_phrase_for_a_wrong_answer() -> None:
    assert true_false_item(STORY).prompt == "The ball is on the bench."
    false = true_false_item(STORY, truth=False)
    assert false.prompt == "The ball is on the table."
    assert false.key is False
    assert false.evidence == ("s2",)
    with pytest.raises(CannotBuild, match="fact 'zz'"):
        true_false_item(STORY, fact="zz")


def test_a_story_without_the_structure_says_what_it_lacks() -> None:
    bare = Story("b", "B", "early", (Sentence("s1", "A cat sat."),))
    for derive, why in [
        (order_item, "three events"),
        (first_item, "two events"),
        (scene_item, "position or contains"),
        (route_item, "three different places"),
        (count_item, "count"),
        (compare_item, "two counts"),
        (difference_item, "two counts"),
        (who_item, "character"),
        (cause_item, "cause relations"),
        (true_false_item, "wrong answer"),
        (gap_item, "wrong answer"),
        (fix_item, "wrong answer"),
        (problem_fix_item, "fix relation"),
        (change_item, "change relation"),
        (clue_item, "three words states"),
        (ordinal_item, "four events"),
    ]:
        with pytest.raises(CannotBuild, match=why):
            derive(bare)
    assert derive_all(bare) == {}
    assert affordances(bare) == frozenset()


def test_the_matrix_builds_every_round_the_example_feeds() -> None:
    cells = {c.round: c for c in matrix(STORY)}
    assert all(c.ok for c in cells.values())
    assert cells["cause"].skills == ("cause",)
    assert set(derive_all(STORY)) == {r.id for r in ROUND_TYPES}
    assert check_matrix(STORY, [r.id for r in ROUND_TYPES]) == []


def test_a_claimed_cell_that_cannot_build_fails_the_check() -> None:
    thin = Story("t", "T", "early", STORY.sentences, entities=STORY.entities, events=STORY.events[:2])
    problems_ = check_matrix(thin, ["order", "nonsense"])
    assert any(p.startswith("order: claimed but cannot build: needs three events") for p in problems_)
    assert "nonsense: no such round type" in problems_
    assert check_matrix(thin) == []  # nothing claimed, and tags and builders agree


def test_tags_that_disagree_with_a_derivation_are_reported() -> None:
    liar = RoundType("route", "place", "order-cards", ("sequence",), route_item)  # tagged by events, builds by places
    thin = Story("t", "T", "early", STORY.sentences, entities=STORY.entities, events=STORY.events[:3])
    out = check_matrix(thin, rounds=[liar])
    assert out
    assert "its tags" in out[0]


def test_levels_say_whether_a_round_is_offered() -> None:
    late = RoundType("first", "sequence", "pick-one", ("event-pair",), first_item, levels=("late",))
    (cell,) = matrix(STORY, [late])
    assert cell.ok
    assert not cell.offered


def test_scene_checks_read_final_pairs() -> None:
    key = {"ball": "bench", "cakes": "bag"}
    assert check_scene([("ball", "bench")], key).reason == "unplaced"
    assert check_scene([("ball", "bench"), ("cakes", "bag"), ("hat", "bag")], key).reason == "extra"
    swapped = check_scene([("ball", "bag"), ("cakes", "bench")], key)
    assert (swapped.correct, swapped.reason, swapped.score) == (False, "swapped", 0.0)


def test_route_and_pair_checks_name_the_slip() -> None:
    route = ("park", "cafe", "home")
    assert check_route(["cafe", "park", "home"], route).reason == "adjacent_swap"
    assert check_route(["cafe", "home", "park"], route).reason == "wrong_start"
    assert check_route(["park"], route).reason == "missing"
    crossed = check_pairs({("a", "y"), ("b", "x")}, {("a", "x"), ("b", "y")})
    assert (crossed.reason, crossed.score) == ("crossed", 0.0)
    assert check_pairs({("a", "x")}, {("a", "x"), ("b", "y")}).reason == "missing"
    assert check_pairs({("a", "x"), ("b", "y"), ("c", "z")}, {("a", "x"), ("b", "y")}).reason == "extra"


def test_gap_takes_the_changed_word_out_of_the_evidence_sentence() -> None:
    item = gap_item(STORY)
    assert item.prompt == "Which word was missing? Mia put the ball on the beep."
    assert [c.text for c in item.cards] == ["bench", "table"]
    assert item.key == ("right",)
    assert item.evidence == ("s2",)


def test_gap_and_fix_read_a_wrong_sentence_by_what_differs() -> None:
    """A seed that is a whole sentence differs from the fact by one word; one that is only the word replaces the phrase."""
    story = Story(
        "p",
        "P",
        "early",
        tuple(
            Sentence(f"s{i}", t) for i, t in enumerate(["Pip is a fox.", "The hat is red.", "It sat by the pond."], 1)
        ),
        facts=(Fact("f1", "colour", "The hat is red.", must_say=("red hat",), evidence=("s2",)),),
        seeds=(Seed("f1", ("The hat is blue.", "The hat is green.", "A hat in a box on the floor")),),
    )
    gap = gap_item(story)
    assert gap.prompt.endswith("The hat is beep.")
    assert {c.text for c in gap.cards} == {"red", "blue", "green"}
    fixed = fix_item(story)
    assert fixed.prompt.startswith("Pip is a fox. The hat is ")
    assert fixed.prompt.endswith("It sat by the pond. One sentence was changed. Which sentence is wrong?")
    assert "red" not in fixed.prompt
    assert fixed.cards[0].id == "wrong"
    assert fixed.cards[0].text in ("The hat is blue.", "The hat is green.")
    assert {c.text for c in fixed.cards[1:]} <= {"Pip is a fox.", "It sat by the pond."}


def test_a_wrong_answer_that_is_not_one_stretch_cannot_make_a_gap() -> None:
    story = Story(
        "p", "P", "early", tuple(Sentence(f"s{i}", t) for i, t in enumerate(["One two three.", "Four five six."], 1)),
        facts=(Fact("f1", "what", "Four five six.", must_say=("five",), evidence=("s2",)),),
        seeds=(Seed("f1", ("Seven eight nine ten.", "a long wrong answer indeed")),),
    )  # fmt: skip
    with pytest.raises(CannotBuild, match="wrong answer"):
        gap_item(story)


def test_fix_needs_a_true_sentence_to_stand_beside() -> None:
    lone = Story(
        "p", "P", "early", (Sentence("s1", "The ball is on the bench."), Sentence("s2", "Hi.")),
        facts=(Fact("f1", "where", "The ball is on the bench.", must_say=("bench",), evidence=("s1",)),),
        seeds=STORY.seeds,
    )  # fmt: skip
    with pytest.raises(CannotBuild, match="another sentence"):
        fix_item(lone)


def test_clue_gives_the_stating_sentence_among_two_others() -> None:
    item = clue_item(STORY)
    assert item.prompt == "Which sentence said this: The ball is on the bench?"
    assert item.cards[0].text == "Mia put the ball on the bench."
    assert len(item.cards) == 3
    assert item.evidence == ("s2",)
    short = Story("s", "S", "early", STORY.sentences[:2], facts=STORY.facts)
    with pytest.raises(CannotBuild, match="three words states"):
        clue_item(short)


def test_ordinal_asks_for_second_or_third_among_other_events() -> None:
    # e3 and e4 share a sentence, so "third" would count two events as one: only "second" is asked of this story
    assert {ordinal_item(STORY, seed=n).prompt for n in range(12)} == {"What happened second?"}
    item = ordinal_item(STORY, seed=1)
    assert item.key[0] in {c.id for c in item.cards}
    assert len(item.cards) == 4
    assert len({c.text for c in item.cards}) == 4


def test_swaps_keep_the_spelling_and_inner_punctuation_of_the_words() -> None:
    story = Story(
        "r", "R", "early", tuple(Sentence(f"s{i}", t) for i, t in enumerate(["He went to Rome today.", "It was a well-known town."], 1)),
        facts=(
            Fact("f1", "where", "He went to Rome today.", must_say=("Rome",), evidence=("s1",)),
            Fact("f2", "what", "It was a well-known town.", must_say=("well-known",), evidence=("s2",)),
            Fact("f3", "what", "The score was 2.", must_say=("2",), evidence=("s1",)),
        ),
        seeds=(Seed("f1", ("Paris",)), Seed("f2", ("quiet",)), Seed("f3", ("-2",))),
    )  # fmt: skip
    seen = {(gap_item(story, seed=n).prompt, tuple(c.text for c in gap_item(story, seed=n).cards)) for n in range(20)}
    assert ("Which word was missing? He went to beep today.", ("Rome", "Paris")) in seen
    assert ("Which word was missing? It was a beep town.", ("well-known", "quiet")) in seen
    fixed = fix_item(story, seed=0)
    assert "Paris" in fixed.prompt or "quiet" in fixed.prompt
    same = Story("s", "S", "early", story.sentences, facts=(story.facts[2],), seeds=(Seed("f3", ("2.",)),))
    with pytest.raises(CannotBuild):
        gap_item(same)


def test_fix_picks_a_swap_that_has_a_sentence_to_stand_beside() -> None:
    story = Story(
        "r", "R", "early", (Sentence("s1", "The hat is red."), Sentence("s2", "Hi.")),
        facts=(
            Fact("f1", "colour", "The hat is red.", must_say=("red",), evidence=("s1",)),
            Fact("f2", "what", "Hi.", must_say=("Hi",), evidence=("s2",)),
        ),
        seeds=(Seed("f1", ("The hat is blue.",)), Seed("f2", ("Bye",))),
    )  # fmt: skip
    for n in range(8):  # the hat sentence has no long sentence beside it, but "Hi" has the hat one: never a failure
        item = fix_item(story, seed=n)
        assert item.cards[0].text == "Bye."
        assert [c.text for c in item.cards[1:]] == ["The hat is red."]


def test_ordinal_leaves_out_places_crowded_by_a_two_event_sentence() -> None:
    crowded = Story(
        "c", "C", "early", tuple(Sentence(f"s{i}", f"Sentence number {i}.") for i in range(1, 5)),
        events=(
            Event("e1", "a", "s1", caption="one"), Event("e2", "b", "s1", caption="two"),
            Event("e3", "c", "s2", caption="three"), Event("e4", "d", "s3", caption="four"), Event("e5", "e", "s4", caption="five"),
        ),
    )  # fmt: skip
    with pytest.raises(CannotBuild, match="alone"):
        ordinal_item(crowded)
    assert "ordinal" not in affordances(crowded)
    same = Story(
        "s", "S", "early", tuple(Sentence(f"s{i}", f"Sentence number {i}.") for i in range(1, 5)),
        events=tuple(Event(f"e{i}", "a", f"s{i}", caption="same") for i in range(1, 5)),
    )  # fmt: skip
    with pytest.raises(CannotBuild):
        ordinal_item(same)


def test_sum_adds_two_counts_of_the_same_thing() -> None:
    story = replace(
        STORY,
        quantities=(
            Quantity("q1", "count", "cakes", 3, sentence="s4"),
            Quantity("q3", "count", "cakes", 2, sentence="s5"),
        ),
    )
    item = sum_item(story, seed=1)
    assert item.key == 5
    assert "cakes" in item.prompt
    assert len({c.text for c in item.cards}) == len(item.cards) >= 3  # no card twice
    assert {"3"} <= {c.text for c in item.cards}  # the larger count alone: what stopping after one count says
    assert item.evidence == ("s4", "s5")
    assert "sums" in affordances(story)
    assert check_matrix(story, claimed=["sum"]) == []


def test_sum_refuses_counts_of_different_things_or_too_many() -> None:
    with pytest.raises(CannotBuild, match="same thing"):
        sum_item(replace(STORY, quantities=STORY.quantities[:2]))  # a count of cakes and a count of balls
    big = replace(STORY, quantities=(Quantity("q1", "count", "cakes", 12), Quantity("q3", "count", "cakes", 9)))
    with pytest.raises(CannotBuild):
        sum_item(big)
    assert "sums" not in affordances(big)


def test_difference_is_the_gap_between_two_different_counted_things() -> None:
    plurals = {"ball": "balls", "bag": "bags"}
    balls = replace(
        STORY, entities=tuple(replace(e, plural=plurals.get(e.id)) if e.id in plurals else e for e in STORY.entities)
    )
    # cakes are counted twice (3 and 2), so they are skipped: 5 bags and 2 balls
    item = difference_item(balls, seed=2)
    assert item.key == 3
    assert item.prompt == "How many more bags than balls?"
    assert len({c.text for c in item.cards}) == len(item.cards) >= 3
    assert "2" in {c.text for c in item.cards}  # the smaller count itself: what reading off one number says
    assert all(int(c.text) >= 0 for c in item.cards)
    assert item.evidence == ("s4",)
    assert "differences" in affordances(STORY)
    assert check_matrix(STORY, claimed=["difference"]) == []


def test_difference_names_the_larger_first_and_refuses_ties_fractions_and_one_thing() -> None:
    flipped = replace(
        STORY,
        entities=tuple(replace(e, plural="balls") if e.id == "ball" else e for e in STORY.entities),
        quantities=(Quantity("q2", "count", "ball", 5, sentence="s4"), Quantity("q1", "count", "cakes", 2)),
    )
    assert difference_item(flipped).key == 3
    assert difference_item(flipped).prompt == "How many more balls than cakes?"
    for quantities in (
        (Quantity("q1", "count", "cakes", 3), Quantity("q2", "count", "ball", 3)),  # a tie has no gap
        (Quantity("q1", "count", "cakes", 3.5), Quantity("q2", "count", "ball", 2)),
        (Quantity("q1", "count", "cakes", 3), Quantity("q3", "count", "cakes", 2)),  # one thing: that is a sum
        (Quantity("q1", "count", "cakes", 30), Quantity("q2", "count", "ball", 2)),
        (
            Quantity("q1", "count", "cakes", 0),
            Quantity("q2", "count", "ball", 2),
        ),  # "no cakes" is not a count to take away
        (Quantity("q1", "count", "cakes", 4, of="mia"), Quantity("q2", "count", "ball", 2, of="sam")),  # other owners
        (  # cakes counted twice: which count is meant is not known
            Quantity("q1", "count", "cakes", 4),
            Quantity("q3", "count", "cakes", 10),
            Quantity("q2", "count", "ball", 2),
        ),
    ):
        story = replace(STORY, quantities=quantities)
        with pytest.raises(CannotBuild):
            difference_item(story)
        assert "differences" not in affordances(story)


def test_hook_skills_are_the_nodes_of_a_subjects_hooks_once_each() -> None:
    story = replace(
        STORY,
        hooks=(
            Hook("h1", "maths", ("maths.calculation.add", "maths.numerals.recognise")),
            Hook("h2", "science", ("science.materials",)),
            Hook("h3", "maths", ("maths.calculation.add",)),
        ),
    )
    assert hook_skills(story, "maths") == ("maths.calculation.add", "maths.numerals.recognise")
    assert hook_skills(story) == ("maths.calculation.add", "maths.numerals.recognise", "science.materials")
    assert hook_skills(STORY, "maths") == ()


def test_sum_asks_in_the_plural_and_refuses_fractions() -> None:
    biscuits = tuple(replace(e, name="biscuit", plural="biscuits") if e.id == "cakes" else e for e in STORY.entities)
    assert "biscuits altogether" in sum_item(replace(STORY, entities=biscuits)).prompt
    half = replace(STORY, quantities=(Quantity("q1", "count", "cakes", 1.5), Quantity("q3", "count", "cakes", 1)))
    with pytest.raises(CannotBuild):
        sum_item(half)
    assert "sums" not in affordances(half)


def test_sum_adds_the_two_parts_when_the_story_states_their_total() -> None:
    three = tuple(Quantity(f"q{i}", "count", "cakes", v) for i, v in enumerate((2, 3, 5)))
    assert sum_item(replace(STORY, quantities=three)).key == 5


def test_sum_is_not_built_from_three_unrelated_counts_or_a_share() -> None:
    three = tuple(Quantity(f"q{i}", "count", "cakes", v) for i, v in enumerate((5, 1, 2)))
    with pytest.raises(CannotBuild):
        sum_item(replace(STORY, quantities=three))
    shared = replace(STORY, sentences=(*STORY.sentences, Sentence("s9", "Mia shares the cakes.")))
    with pytest.raises(CannotBuild):
        sum_item(shared)


def test_sum_names_a_shared_sentence_once() -> None:
    assert sum_item(STORY).evidence == ("s4",)  # both cake counts come from the one sentence


def test_coverage_counts_the_ways_a_fact_is_tested_and_asks_for_a_held_out_one() -> None:
    (cover,) = coverage(STORY)
    assert cover.fact == "f1"
    assert "truefalse" in cover.rounds
    assert "truefalse" in cover.held_out
    assert "scene" in cover.rounds  # a round about where things are, on s2's text
    assert "order" in cover.rounds
    assert cover.problem == ""

    bare = replace(STORY, seeds=())  # no wrong answer: only the clue still asks it in another form
    (thin,) = coverage(bare)
    assert thin.held_out == ("clue",)
    assert thin.problem == ""

    one_sentence = replace(STORY, seeds=(), sentences=STORY.sentences[:2], events=(), relations=(), quantities=())
    (alone,) = coverage(one_sentence)  # too short for a clue, and nothing else touches it
    assert alone.held_out == ()
    assert "fewer than two" in alone.problem

    two_sentences = replace(
        STORY, seeds=(), sentences=STORY.sentences[:2]
    )  # event rounds only, all asking what was heard
    (heard,) = coverage(two_sentences)
    assert len(heard.rounds) >= 2
    assert heard.held_out == ()
    assert heard.problem == "no held-out round asks it in a form the text did not use"

    cloze = Question("q1", "gap", "skill", "Where?", (Choice("c1", "box"), Choice("c2", "bag")), ("c1",), ("s2",))
    (gapped,) = coverage(replace(two_sentences, questions=(cloze,)))
    assert gapped.held_out == ("gap",)  # the story's own cloze is a held-out form
    assert gapped.problem == ""

    assert coverage(replace(STORY, facts=(), seeds=())) == ()


PLAIN = replace(
    STORY, relations=tuple(r for r in STORY.relations if r.kind not in ("fix", "change"))
)  # no fix, no change


def test_problem_and_fix_says_the_problem_and_offers_the_fix_among_other_events() -> None:
    item = problem_fix_item(STORY)
    assert item.round == "problem_fix"
    assert item.key == ("e5",)
    assert item.prompt.endswith("What did they do about it?")
    assert "e5" in {c.id for c in item.cards}
    assert 2 <= len(item.cards) <= 3
    assert not {"e3", "e4"} & {c.id for c in item.cards}  # never the problem itself, nor its sentence-mate
    assert item.evidence == ("s3", "s5")
    assert problem_fix_item(STORY, seed=2) == problem_fix_item(STORY, seed=2)


def test_problem_and_fix_needs_a_fix_told_after_its_problem_and_another_event() -> None:
    with pytest.raises(CannotBuild, match="fix relation"):
        problem_fix_item(PLAIN)
    backwards = replace(STORY, relations=(Relation("r5", "fix", "e5", "e3"),))
    with pytest.raises(CannotBuild, match="fix relation"):
        problem_fix_item(backwards)
    bare = replace(STORY, events=(STORY.events[2], STORY.events[4]))
    with pytest.raises(CannotBuild, match="another event"):
        problem_fix_item(bare)


def test_problem_and_fix_never_offers_another_remedy_or_a_twin_card() -> None:
    both = replace(STORY, relations=(*STORY.relations, Relation("r8", "fix", "e3", "e2")))
    for seed in range(6):
        item = problem_fix_item(both, seed=seed)
        assert item.key[0] in {c.id for c in item.cards}
        assert {"e2", "e5"} & {c.id for c in item.cards} == {item.key[0]}  # the other remedy is never a wrong card
    twin = replace(STORY, events=tuple(replace(e, caption="same") if e.id != "e3" else e for e in STORY.events))
    with pytest.raises(CannotBuild):
        problem_fix_item(twin)
    assert "fixes" not in affordances(twin)  # the tag and the builder agree


def test_then_and_now_needs_both_words_in_the_story() -> None:
    absent = replace(
        STORY, relations=tuple(replace(r, detail="zzz>yyy") if r.kind == "change" else r for r in STORY.relations)
    )
    with pytest.raises(CannotBuild, match="change relation"):
        change_item(absent)
    assert "changes" not in affordances(absent)


def test_then_and_now_gives_how_it_was_and_asks_how_it_came_to_be() -> None:
    item = change_item(STORY)
    assert item.round == "change"
    assert item.prompt == "Then the ball was three. What is it now?"
    assert item.key == ("two",)
    assert {c.id for c in item.cards} == {"two", "three"}  # one change gives the two words
    assert item.evidence == ("s2",)
    more = replace(STORY, relations=(*STORY.relations, Relation("r7", "change", "park", "e1", detail="park>cafe")))
    assert {c.id for c in change_item(more, seed=0).cards} >= {"two", "three"} or {"park", "cafe"} <= {
        c.id for c in change_item(more, seed=0).cards
    }
    assert {c.text for c in change_item(more, seed=1).cards} - {"park", "cafe", "two", "three"} == set()
    with pytest.raises(CannotBuild, match="change relation"):
        change_item(PLAIN)


def test_then_and_now_asks_after_a_character_by_name_and_pronoun() -> None:
    def asked(pronoun: str | None) -> str:
        ents = tuple(replace(e, pronoun=pronoun) if e.id == "mia" else e for e in STORY.entities)
        rel = Relation("r9", "change", "mia", "e2", detail="three>two")
        return change_item(replace(STORY, entities=ents, relations=(rel,))).prompt

    assert asked("she") == "Then Mia was three. How is she now?"
    assert asked("he").endswith("How is he now?")
    assert asked("they").endswith("How are they now?")
    assert asked(None) == "Then Mia was three. How is Mia now?"
    bad = replace(STORY, entities=tuple(replace(e, pronoun="she") if e.id == "ball" else e for e in STORY.entities))
    assert "entity 'ball': only a character has a pronoun or a species" in problems(bad)


def test_the_new_rounds_are_tagged_built_and_checked_by_the_matrix() -> None:
    assert {"fixes", "changes"} <= affordances(STORY)
    assert not {"fixes", "changes"} & affordances(PLAIN)
    assert {"problem_fix", "change"} <= set(derive_all(STORY))
    assert check_matrix(STORY, claimed=["problem_fix", "change"]) == []
    assert any("problem_fix" in e for e in check_matrix(PLAIN, claimed=["problem_fix"]))
