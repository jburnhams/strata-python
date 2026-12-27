"""The test scene of strata-taxonomy's master plan: a child, a brown table, and a blue table with a broken leg that is
later mended. The right questions are asked and the impossible ones are refused."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.clients.taxonomy import WorldFacts
from strata_python.scene import Scene, build
from strata_python.scene_questions import About, Moment, Question, SpatialRelation, Telling, Told

# Open English WordNet ids, as taxonomies' data/meanings/links.csv gives them. "leg" there is a limb first; this is its
# other meaning, a support of a piece of furniture. The lists have "sit" for what the child is seen doing.
MEANINGS = {
    "child": "oewn-09937051-n",
    "table": "oewn-04386330-n",
    "leg": "oewn-03660152-n",
    "brown": "oewn-00373173-s",
    "blue": "oewn-00371931-s",
    "wood": "oewn-15122728-n",
    "broken": "oewn-00289948-a",
    "whole": "oewn-00516809-a",
    "mend": "oewn-00261534-v",
    "sitting": "oewn-01545905-v",
}
CHILD = {"id": "child", "type": "object", "props": {"kind": "child", "art": "child"}}
BROKEN: dict[About, str] = {"colour": "blue", "state": "broken", "part": "leg"}
MENDED: dict[About, str] = {"colour": "blue", "state": "whole"}
BROWN: dict[About, str] = {"colour": "brown", "state": "whole"}


def table(ident: str, **props: str) -> dict[str, Any]:
    return {"id": ident, "type": "object", "props": {"kind": "table", "art": f"table {ident}", **props}}


def picture(*nodes: dict[str, Any]) -> Scene:
    return build({"layout": "row", "nodes": list(nodes)}, 1)


ROOM = picture(CHILD, table("t1"), table("t2"))


def wooden(*things: str) -> tuple[Told, ...]:
    return tuple(Told(thing=t, about="material", value="wood") for t in things)


def telling(*wood: str) -> Telling:
    before = Moment(
        scene=ROOM, shows={"t1": BROWN, "t2": BROKEN, "child": {"doing": "sitting"}}, told=wooden(*wood or ("t1", "t2"))
    )
    after = Moment(scene=ROOM, shows={"t1": BROWN, "t2": MENDED, "child": {"doing": "sitting"}})
    return Telling(moments=(before, after), meanings=MEANINGS)


def which(about: About, value: str, moment: int = 0, kind: str = "table", ask: Any = "which") -> Question:
    return Question(ask=ask, kind=kind, about=about, value=value, moment=moment)


def test_every_question_asked_has_the_one_right_answer() -> None:
    t = telling()
    asked, _ = t.questions()
    assert {(q.moment, t.text(q), t.answer(q)) for q in asked} == {
        (0, "Which table is brown?", "t1"),
        (0, "Which table is blue?", "t2"),
        (0, "Which table is broken?", "t2"),
        (0, "Which table is whole?", "t1"),
        (0, "Which table has a broken leg?", "t2"),
        (0, "What colour is the whole table?", "brown"),
        (0, "What colour is the broken table?", "blue"),
        (0, "Which part of the blue table is broken?", "leg"),
        (0, "What is the brown table made of?", "wood"),
        (0, "What is the blue table made of?", "wood"),
        (0, "What is the child doing?", "sitting"),
        (1, "Which table is brown?", "t1"),
        (1, "Which table is blue?", "t2"),
        (1, "Which table was mended?", "t2"),
        (1, "What is the brown table made of?", "wood"),
        (1, "What is the blue table made of?", "wood"),
        (1, "What is the child doing?", "sitting"),
    }


@pytest.mark.parametrize(
    ("question", "why"),
    [
        (which("material", "wood"), "every table is made of wood"),
        (which("state", "broken", moment=1), "no table is broken"),
        (which("state", "whole", moment=1), "every table is whole"),
        (which("colour", "green"), "no table is green"),
        (which("colour", "blue", kind="child"), "there is only one child, so there is nothing to choose"),
        (which("colour", "blue", kind="chair"), "there is no chair"),
        (which("state", "whole", ask="changed"), "nothing came before the first picture"),
        (which("state", "broken", moment=1, ask="changed"), "no table got broken"),
        (which("colour", "blue", moment=1, ask="changed"), "no table is blue now and was not before"),
        (Question(ask="what", thing="child", about="colour"), "nothing shows or says the colour of child"),
        (Question(ask="what", thing="t1", about="part"), "nothing on t1 is broken"),
        (Question(ask="what", thing="t1", about="state"), "there is no plain way to ask for the state of a thing"),
        (Question(ask="what", thing="t9", about="colour"), "t9 is not in the picture"),
        # Both are whole now and both are wood, so only the colour tells them apart.
        (
            Question(ask="what", thing="t1", about="colour"),
            "nothing but the answer tells t1 from the other table",
        ),
        (which("colour", "blue", moment=2), "there is no moment 2"),
    ],
)
def test_a_question_without_one_answer_is_refused(question: Question, why: str) -> None:
    t = telling()
    assert t.problem(question) == why
    with pytest.raises(ValueError, match=why):
        t.text(question)


def test_not_known_is_not_false() -> None:
    # Only the brown table is said to be wood. The blue one may be too, so "which" has no answer the learner can reach.
    t = telling("t1")
    assert t.problem(which("material", "wood")) == "nothing shows or says whether t2 is made of wood"
    assert t.text(Question(ask="what", thing="t1", about="material", moment=0)) == "What is the brown table made of?"
    assert t.problem(Question(ask="what", thing="t2", about="material")) == "nothing shows or says the material of t2"


def test_more_than_one_and_a_thing_that_was_not_there() -> None:
    three = picture(table("t1"), table("t2"), table("t3"))
    first = Moment(scene=picture(table("t1"), table("t2")), shows={"t1": BROWN, "t2": MENDED})
    t = Telling(moments=(first, Moment(scene=three, shows={"t1": BROWN, "t2": BROWN, "t3": MENDED})), meanings=MEANINGS)
    assert t.problem(which("colour", "brown", moment=1)) == "more than one table is brown"
    assert t.problem(which("colour", "brown", 1, ask="changed")) == "t3 was not in the picture before"


def test_the_apps_own_picture_shows_only_what_is_recorded_of_it() -> None:
    # strata-react ignores the colour and state of a node drawn with `art`.
    scene = picture(table("t1", colour="brown"), table("t2", colour="blue", state="broken"))
    silent = Telling(moments=(Moment(scene=scene),), meanings=MEANINGS)
    assert silent.questions()[0] == []
    with pytest.raises(ValidationError, match="t2 is blue in the scene and brown in its picture"):
        Moment(scene=scene, shows={"t2": BROWN})


def test_the_built_drawings_show_their_colour_and_state() -> None:
    chairs = [
        {"id": "c1", "type": "object", "props": {"kind": "chair", "colour": "brown"}},
        {"id": "c2", "type": "object", "props": {"kind": "chair", "colour": "blue", "state": "broken"}},
        {"id": "p", "type": "object", "props": {"kind": "child", "doing": "sitting"}},
        {"id": "l", "type": "label", "props": {"text": "Chairs"}},
    ]
    t = Telling(moments=(Moment(scene=picture(*chairs)),), meanings=MEANINGS | {"chair": "oewn-03005231-n"})
    assert t.answer(which("state", "broken", kind="chair")) == "c2"
    # Drawn broken, but nothing says where.
    assert t.problem(Question(ask="what", thing="c2", about="part")) == "nothing shows or says the part of c2"
    assert t.answer(Question(ask="what", thing="p", about="doing")) == "sitting"


def test_a_thing_can_be_told_apart_by_what_was_told() -> None:
    told = (*wooden("t1"), Told(thing="t2", about="material", value="metal"))
    t = Telling(
        moments=(Moment(scene=ROOM, shows={"t1": {"colour": "brown"}}, told=told),), meanings=MEANINGS | {"metal": "m"}
    )
    assert t.text(Question(ask="what", thing="t1", about="colour")) == "What colour is the table that is made of wood?"


def test_words_are_compared_by_meaning_and_each_needs_one() -> None:
    desk = {"id": "t2", "type": "object", "props": {"kind": "board", "colour": "blue"}}
    one = {"id": "t1", "type": "object", "props": {"kind": "table", "colour": "brown"}}
    moments = (Moment(scene=picture(one, desk)),)
    assert (
        Telling(moments=moments, meanings=MEANINGS | {"board": MEANINGS["table"]}).answer(which("colour", "blue"))
        == "t2"
    )
    with pytest.raises(ValidationError, match="no meaning given for: board"):
        Telling(moments=moments, meanings=MEANINGS)
    without = {k: v for k, v in MEANINGS.items() if k != "mend"}
    with pytest.raises(ValidationError, match="no meaning given for: mend"):
        Telling(moments=telling().moments, meanings=without)


@pytest.mark.parametrize(
    ("moment", "why"),
    [
        ({"shows": {"t9": BROWN}}, "t9 is not drawn with the app's own picture"),
        ({"shows": {"t1": {"material": "wood"}}}, "a picture cannot show the material of t1: tell it"),
        ({"told": wooden("t9")}, "t9 is told of and not in the scene"),
        (
            {"shows": {"t1": BROWN}, "told": [Told(thing="t1", about="colour", value="blue")]},
            "t1 is told to be blue and is brown",
        ),
        ({"shows": {"t1": BROWN | {"part": "leg"}}}, "t1 has a broken leg and is whole"),
    ],
)
def test_a_moment_that_contradicts_itself_is_refused(moment: dict[str, Any], why: str) -> None:
    with pytest.raises(ValidationError, match=why):
        Moment(scene=ROOM, **moment)


def test_a_thing_stays_what_it_is() -> None:
    swapped = picture({"id": "t1", "type": "object", "props": {"kind": "child"}})
    with pytest.raises(ValidationError, match="t1 is not the same kind of thing in every moment"):
        Telling(moments=(Moment(scene=picture(table("t1"))), Moment(scene=swapped)), meanings=MEANINGS)


def test_a_question_says_which_thing_or_which_kind() -> None:
    with pytest.raises(ValidationError, match="takes a thing"):
        Question(ask="which", thing="t1", about="colour")


def test_spatial_relations_and_closed_container_occlusion() -> None:
    box = {"id": "b1", "type": "object", "props": {"kind": "box", "art": "box"}}
    ball = {"id": "ball1", "type": "object", "props": {"kind": "ball", "art": "ball"}}
    scene = picture(box, ball)
    m_open = Moment(
        scene=scene,
        shows={"b1": {"state": "open"}, "ball1": {"colour": "red", "state": "whole"}},
        relations=(SpatialRelation(subject="ball1", relation="inside", target="b1"),),
    )
    m_closed = Moment(
        scene=scene,
        shows={"b1": {"state": "closed"}, "ball1": {"colour": "red", "state": "broken"}},
        relations=(SpatialRelation(subject="ball1", relation="inside", target="b1"),),
    )
    m_closed_told = Moment(
        scene=scene,
        shows={"b1": {"state": "locked"}, "ball1": {"colour": "blue"}},
        told=(Told(thing="ball1", about="state", value="whole"),),
        relations=(SpatialRelation(subject="ball1", relation="inside", target="b1"),),
    )
    meanings = MEANINGS | {
        "box": "oewn-box",
        "ball": "oewn-ball",
        "red": "oewn-red",
        "open": "oewn-open",
        "closed": "oewn-closed",
        "locked": "oewn-locked",
    }
    t = Telling(moments=(m_open, m_closed, m_closed_told), meanings=meanings)
    assert t.is_visible(0, "ball1") is True
    assert t.is_visible(1, "ball1") is False
    assert t.is_visible(2, "ball1") is False
    # Colour recalled from moment 0 (lasting), while moment 1's broken state is hidden behind the closed lid.
    assert t.known(1)["ball1"]["colour"] == "red"
    assert "state" not in t.known(1)["ball1"]
    # Explicit told fact in moment 2 still applies despite occlusion.
    assert t.known(2)["ball1"]["state"] == "whole"
    assert t.known(2)["ball1"]["colour"] == "red"  # visual change hidden while locked

    with pytest.raises(ValidationError, match="on_floor takes no target"):
        SpatialRelation(subject="ball1", relation="on_floor", target="b1")
    with pytest.raises(ValidationError, match="requires a target"):
        SpatialRelation(subject="ball1", relation="inside")
    with pytest.raises(ValidationError, match="itself"):
        SpatialRelation(subject="ball1", relation="touching", target="ball1")
    with pytest.raises(ValidationError, match="not in the scene"):
        Moment(scene=scene, relations=(SpatialRelation(subject="ghost", relation="on_floor"),))


def test_world_fact_comparisons_affordances_relations_and_locked_precondition() -> None:
    box = {"id": "b1", "type": "object", "props": {"kind": "box", "art": "box"}}
    apple = {"id": "a1", "type": "object", "props": {"kind": "apple", "art": "apple"}}
    elephant = {"id": "e1", "type": "object", "props": {"kind": "elephant", "art": "elephant"}}
    table_a = {"id": "t1", "type": "object", "props": {"kind": "table", "art": "t1"}}
    table_b = {"id": "t2", "type": "object", "props": {"kind": "box", "art": "b2"}}
    scene = picture(box, table_b, apple, elephant, table_a)
    m = Moment(
        scene=scene,
        shows={"b1": {"state": "locked"}, "t2": {"state": "closed"}},
        relations=(
            SpatialRelation(subject="a1", relation="on_top", target="t1"),
            SpatialRelation(subject="e1", relation="on_floor"),
        ),
    )
    world = {
        "box": WorldFacts(measure="l", size_m=0.5, mass_kg=1.5, affordances=("container", "openable")),
        "apple": WorldFacts(measure="d", size_m=0.08, mass_kg=0.18, affordances=("edible", "holdable")),
        "elephant": WorldFacts(measure="h", size_m=3.0, mass_kg=5000.0, affordances=("living", "rideable")),
        "table": WorldFacts(measure="h", size_m=0.75, mass_kg=0.0, affordances=("support_surface", "immovable")),
    }
    meanings = MEANINGS | {
        "box": "oewn-box",
        "apple": "oewn-apple",
        "elephant": "oewn-elephant",
        "closed": "oewn-closed",
        "locked": "oewn-locked",
    }
    t = Telling(moments=(m,), meanings=meanings, world=world)
    assert t.can_open(0, "b1") == (False, "b1 is locked")
    assert t.can_open(0, "t2") == (True, None)
    assert t.can_open(0, "a1") == (False, "a1 is not openable")
    assert t.answer(Question(ask="which", kind="box", about="affordance", value="openable")) == "t2"

    # Mass comparison works for movable items and refuses immovable or close pairs.
    q_heavy = Question(ask="compare", about="mass", value="heavier", things=("a1", "e1"))
    assert t.answer(q_heavy) == "e1"
    assert t.text(q_heavy) == "Which thing is heavier?"
    assert t.problem(Question(ask="compare", about="mass", value="lighter", things=("a1", "e1"))) is None
    assert t.answer(Question(ask="compare", about="mass", value="lighter", things=("a1", "e1"))) == "a1"
    assert (
        t.problem(Question(ask="compare", about="mass", value="heavier", things=("a1", "t1")))
        == "the movable mass of t1 is not known"
    )
    assert (
        t.problem(Question(ask="compare", about="size", value="bigger", things=("a1", "e1")))
        == "cannot compare sizes with different measures"
    )

    # Relation queries.
    q_rel = Question(ask="which", kind="box", about="relation", value="inside:t1")
    assert t.problem(q_rel) == "no box is inside the table"
    m_rel = Moment(
        scene=picture(box, table_b, apple),
        shows={"b1": {"state": "open"}, "t2": {"state": "open"}},
        relations=(SpatialRelation(subject="b1", relation="on_top", target="a1"),),
    )
    t_rel = Telling(moments=(m_rel,), meanings=meanings | {"open": "oewn-open"}, world=world)
    q_on = Question(ask="which", kind="box", about="relation", value="on_top:a1")
    assert t_rel.answer(q_on) == "b1"
    assert t_rel.text(q_on) == "Which box is on top of the apple?"
    with pytest.raises(ValidationError, match="supports only"):
        Question(ask="compare", about="colour", value="bigger", things=("a1", "e1"))
    with pytest.raises(ValidationError, match="either kind or things"):
        Question(ask="compare", kind="box", about="mass", value="heavier", things=("a1", "e1"))
    with pytest.raises(ValidationError, match="only valid for ask='compare'"):
        Question(ask="which", kind="table", about="size", value="bigger")

    # Positive-mass immovable record is still refused for mass comparisons.
    heavy_table = WorldFacts(measure="h", size_m=0.75, mass_kg=120.0, affordances=("support_surface", "immovable"))
    t_imm = Telling(moments=(m,), meanings=meanings, world=world | {"table": heavy_table})
    assert (
        t_imm.problem(Question(ask="compare", about="mass", value="heavier", things=("a1", "t1")))
        == "the movable mass of t1 is not known"
    )

    # Nested occlusion: apple inside open box inside closed chest hides both box and apple.
    chest = {"id": "c1", "type": "object", "props": {"kind": "chest", "art": "chest"}}
    nested = Moment(
        scene=picture(chest, box, apple, table_b),
        shows={
            "c1": {"state": "closed"},
            "b1": {"state": "open", "colour": "red"},
            "a1": {"colour": "green"},
            "t2": {"state": "locked"},
        },
        relations=(
            SpatialRelation(subject="b1", relation="inside", target="c1"),
            SpatialRelation(subject="a1", relation="inside", target="b1"),
        ),
    )
    t_nested = Telling(
        moments=(nested,),
        meanings=meanings | {"chest": "oewn-chest", "open": "oewn-open", "red": "oewn-red", "green": "oewn-green"},
        world=world
        | {"chest": WorldFacts(measure="h", size_m=0.8, mass_kg=15.0, affordances=("container", "openable"))},
    )
    assert t_nested.is_visible(0, "c1") is True
    assert t_nested.is_visible(0, "b1") is False
    assert t_nested.is_visible(0, "a1") is False
    assert t_nested.known(0)["a1"] == {}
    assert t_nested.can_open(0, "b1") == (False, "the state of b1 is not known")
    assert (
        t_nested.problem(Question(ask="which", kind="box", about="affordance", value="openable"))
        == "nothing shows or says whether b1 is locked"
    )

    # `changed` checks previous moment for relation/affordance questions too.
    assert t_rel.problem(Question(ask="changed", kind="box", about="relation", value="on_top:a1")) == (
        "nothing came before the first picture"
    )
    m_before = Moment(scene=picture(box, table_b, apple), shows={"b1": {"state": "open"}, "t2": {"state": "open"}})
    t_chg = Telling(moments=(m_before, m_rel), meanings=meanings | {"open": "oewn-open"}, world=world)
    q_chg = Question(ask="changed", kind="box", about="relation", value="on_top:a1")
    assert t_chg.answer(q_chg) == "b1"
    assert t_chg.text(q_chg) == "Which box is on top of the apple now and was not before?"
    t_same = Telling(moments=(m_rel, m_rel), meanings=meanings | {"open": "oewn-open"}, world=world)
    assert t_same.problem(q_chg) == "no box is on top of the apple now and was not before"
