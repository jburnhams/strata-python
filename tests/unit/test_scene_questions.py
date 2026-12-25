"""The test scene of strata-taxonomy's master plan: a child, a brown table, and a blue table with a broken leg that is
later mended. The right questions are asked and the impossible ones are refused."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from strata_python.scene import Scene, build
from strata_python.scene_questions import About, Moment, Question, Telling, Told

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
