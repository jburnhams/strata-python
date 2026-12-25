"""What may be asked about a scene: only what the learner can work out from what they are shown or told.

A scene (`strata_python.scene`) says what is drawn and scores nothing. This reads one or more of them, with what the
learner is told beside each, as facts, and says which questions have exactly one answer in those facts and why the
others do not.

    moments = [
        Moment(scene=before, shows={"t2": {"colour": "blue", "state": "broken", "part": "leg"}}, told=[wood("t1")]),
        Moment(scene=after, shows={"t2": {"colour": "blue", "state": "whole"}}),
    ]
    telling = Telling(moments=moments, meanings={"table": "oewn-04386330-n", ...})
    telling.problem(Question(ask="which", kind="table", about="material", value="wood"))  # "every table is wood"
    asked, refused = telling.questions()

Why it is shaped this way:

- **Not known is not false.** "Which table is made of wood?" has no answer when one table is wood and nothing says what
  the other is made of. So a question needs the fact for every thing it could be about, not only for its answer.
- **A picture of the app's own shows only what is recorded of it.** strata-react draws `art` as it is and ignores the
  node's colour and state, so the node may say blue over a drawing of a brown table. Those facts come from
  `Moment.shows`, and a node that disagrees with it is refused.
- **What a thing is made of cannot be seen**, so a picture may not claim it: it is told or it is not known.
- **Every word names its meaning.** "Leg" is a limb and a part of a table, so each word used carries its Open English
  WordNet id, as taxonomies' `data/meanings` lists them, and things are compared by meaning: a sofa and a couch are
  the same kind.

Standard library and pydantic only; no clock.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator

from strata_python.scene import Node, Scene

__all__ = ["About", "Moment", "Question", "Refusal", "Telling", "Told"]

About = Literal["colour", "state", "part", "material", "doing"]  # `part` is the broken part of a broken thing
_ABOUT: tuple[About, ...] = get_args(About)
_UNSEEN = frozenset({"material"})
# What stays true in a later moment that does not say otherwise. A broken thing may have been mended since.
_LASTING = frozenset({"colour", "material"})
_NONE = ""  # known to have none: a whole table has no broken part

# How each fact is said of a thing, and asked for. `state` has no "what" question a child would be asked.
_IS: dict[About, str] = {
    "colour": "is {}",
    "state": "is {}",
    "part": "has a broken {}",
    "material": "is made of {}",
    "doing": "is {}",
}
_WHAT: dict[About, str] = {
    "colour": "What colour is {}?",
    "part": "Which part of {} is broken?",
    "material": "What is {} made of?",
    "doing": "What is {} doing?",
}
# The changes that have a verb: the word whose meaning is needed, and how it is said.
_CHANGE: dict[tuple[str, str], tuple[str, str]] = {
    ("broken", "whole"): ("mend", "was mended"),
    ("whole", "broken"): ("break", "got broken"),
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Told(_Frozen):
    """Something said or read to the learner about one thing in the scene."""

    thing: str
    about: About
    value: str = Field(min_length=1, max_length=40)


class Moment(_Frozen):
    """One picture and what is told with it. A thing keeps its node id from one moment to the next."""

    scene: Scene
    shows: Mapping[str, Mapping[About, str]] = Field(default_factory=dict)  # node id: what the app's own picture shows
    told: tuple[Told, ...] = ()

    def things(self) -> dict[str, Node]:
        return {n.id: n for n in self.scene.nodes if n.type == "object"}

    @model_validator(mode="after")
    def _check(self) -> Moment:
        things = self.things()
        for ident, seen in self.shows.items():
            if ident not in things or "art" not in things[ident].props:
                raise ValueError(f"{ident} is not drawn with the app's own picture")
            if hidden := _UNSEEN & set(seen):
                raise ValueError(f"a picture cannot show the {min(hidden)} of {ident}: tell it")
            props = things[ident].props
            for about, value in seen.items():
                if props.get(about, value) != value:
                    raise ValueError(f"{ident} is {props[about]} in the scene and {value} in its picture")
        for t in self.told:
            if t.thing not in things:
                raise ValueError(f"{t.thing} is told of and not in the scene")
        self.facts()  # raises where the telling and the picture disagree
        return self

    def facts(self) -> dict[str, dict[About, str]]:
        """What this moment alone says of each thing. What is missing is not known."""
        out: dict[str, dict[About, str]] = {}
        for ident, node in self.things().items():
            known: dict[About, str] = {}
            if "art" in node.props:
                known |= self.shows.get(ident, {})
            else:
                known["state"] = node.props.get("state") or "whole"  # drawn with nothing wrong unless it says so
                if "colour" in node.props:
                    known["colour"] = node.props["colour"]
                if "doing" in node.props:
                    known["doing"] = node.props["doing"]
            for t in self.told:
                if t.thing == ident:
                    if known.get(t.about, t.value) != t.value:
                        raise ValueError(f"{ident} is told to be {t.value} and is {known[t.about]}")
                    known[t.about] = t.value
            if "state" in known and known["state"] != "broken":
                if known.get("part"):
                    raise ValueError(f"{ident} has a broken {known['part']} and is {known['state']}")
                known["part"] = _NONE
            out[ident] = known
        return out


class Question(_Frozen):
    """`which` asks for the thing of a `kind` that a fact is true of, `what` for a fact of one `thing`, and `changed` for
    the thing of a `kind` whose fact became `value` since the moment before."""

    ask: Literal["which", "what", "changed"]
    about: About
    kind: str | None = None
    thing: str | None = None
    value: str | None = None
    moment: int = Field(default=-1, ge=-1)  # the picture in front of the learner; -1 is the last

    @model_validator(mode="after")
    def _check(self) -> Question:
        given = {k for k in ("kind", "thing", "value") if getattr(self, k) is not None}
        if given != ({"thing"} if self.ask == "what" else {"kind", "value"}):
            raise ValueError("`what` takes a thing; `which` and `changed` take a kind and a value")
        return self


class Refusal(_Frozen):
    """A question not to ask, and why."""

    question: Question
    why: str


class Telling(_Frozen):
    """What a learner is shown and told, in order, with the meaning of every word it uses."""

    moments: tuple[Moment, ...] = Field(min_length=1)
    meanings: Mapping[str, str]

    @model_validator(mode="after")
    def _check(self) -> Telling:
        if missing := sorted(self.words() - set(self.meanings)):
            raise ValueError(f"no meaning given for: {', '.join(missing)}")
        kinds: dict[str, str] = {}
        for m in self.moments:
            for ident, node in m.things().items():
                kind = self._means(node.props["kind"])
                if kinds.setdefault(ident, kind) != kind:
                    raise ValueError(f"{ident} is not the same kind of thing in every moment")
        return self

    def words(self) -> set[str]:
        """Every word whose meaning is needed: the kinds, what is said of them, and the changes."""
        out = {n.props["kind"] for m in self.moments for n in m.things().values()}
        out |= {v for i in range(len(self.moments)) for known in self.known(i).values() for v in known.values() if v}
        for i in range(1, len(self.moments)):
            before, after = self.known(i - 1), self.known(i)
            for ident in before.keys() & after.keys():
                change = (before[ident].get("state", ""), after[ident].get("state", ""))
                if change in _CHANGE:
                    out.add(_CHANGE[change][0])
        return out

    def known(self, moment: int) -> dict[str, dict[About, str]]:
        """What the learner knows of each thing in this picture, with what they learnt before and still holds."""
        lasting: dict[str, dict[About, str]] = {}
        facts: dict[str, dict[About, str]] = {}
        for m in self.moments[: self._index(moment) + 1]:
            facts = {ident: lasting.get(ident, {}) | known for ident, known in m.facts().items()}
            lasting |= {i: {a: v for a, v in known.items() if a in _LASTING} for i, known in facts.items()}
        return facts

    def problem(self, q: Question) -> str | None:
        """Why the question must not be asked, or None when what is shown and told gives it one answer."""
        try:
            self.answer(q)
        except ValueError as e:
            return str(e)
        return None

    def answer(self, q: Question) -> str:
        """The answer: a thing's id, or for `what` the word. `ValueError` says why there is none, or more than one."""
        at = self._index(q.moment)
        known = self.known(at)
        if q.ask == "what":
            return self._what(q, known, at)
        things = self._of_kind(str(q.kind), at)
        if not things:
            raise ValueError(f"there is no {q.kind}")
        if len(things) == 1:
            raise ValueError(f"there is only one {q.kind}, so there is nothing to choose")
        true = self._true(q, things, known, _IS[q.about].format(q.value))
        if q.ask == "changed":
            if at == 0:
                raise ValueError("nothing came before the first picture")
            if gone := [t for t in things if t not in self.moments[at - 1].things()]:
                raise ValueError(f"{gone[0]} was not in the picture before")
            already = self._true(q, things, self.known(at - 1), f"{_IS[q.about].format(q.value)} in the picture before")
            true = [t for t in true if t not in already]
        if not true:
            raise ValueError(f"no {q.kind} {self._said(q)}")
        if len(true) == len(things):
            raise ValueError(f"every {q.kind} {self._said(q)}")
        if len(true) > 1:
            raise ValueError(f"more than one {q.kind} {self._said(q)}")
        return true[0]

    def text(self, q: Question) -> str:
        """The question in plain words. Ask `problem` first: this raises where that has something to say."""
        self.answer(q)
        if q.ask != "what":
            return f"Which {q.kind} {self._said(q)}?"
        at = self._index(q.moment)
        return _WHAT[q.about].format(self._name(str(q.thing), q.about, self.known(at), at))

    def questions(self) -> tuple[list[Question], list[Refusal]]:
        """Every question the words in the telling could make: those to ask, and those refused with the reason."""
        asked: list[Question] = []
        refused: list[Refusal] = []
        for q in self._possible():
            why = self.problem(q)
            if why is None:
                asked.append(q)
            else:
                refused.append(Refusal(question=q, why=why))
        return asked, refused

    # ------------------------------------------------------------ parts

    def _possible(self) -> Iterator[Question]:
        said = [known for i in range(len(self.moments)) for known in self.known(i).values()]
        for i, m in enumerate(self.moments):
            kinds = dict.fromkeys(n.props["kind"] for n in m.things().values())
            for about in _ABOUT:
                for value in dict.fromkeys(k[about] for k in said if k.get(about)):
                    for kind in kinds:
                        yield Question(ask="which", kind=kind, about=about, value=value, moment=i)
                        if i:
                            yield Question(ask="changed", kind=kind, about=about, value=value, moment=i)
                if about in _WHAT:
                    for ident in m.things():
                        yield Question(ask="what", thing=ident, about=about, moment=i)

    def _index(self, moment: int) -> int:
        if moment >= len(self.moments):
            raise ValueError(f"there is no moment {moment}")
        return len(self.moments) - 1 if moment < 0 else moment

    def _means(self, word: str) -> str:
        # A word the telling does not use has no meaning here, so it matches only itself.
        return self.meanings.get(word, word)

    def _of_kind(self, kind: str, at: int) -> list[str]:
        things = self.moments[at].things()
        return [i for i, n in things.items() if self._means(n.props["kind"]) == self._means(kind)]

    def _true(self, q: Question, things: list[str], known: dict[str, dict[About, str]], said: str) -> list[str]:
        """The things the fact is true of; refuses when it is not known for one of them."""
        for t in things:
            if q.about not in known[t]:
                raise ValueError(f"nothing shows or says whether {t} {said}")
        return [t for t in things if self._means(known[t][q.about]) == self._means(str(q.value))]

    def _said(self, q: Question) -> str:
        if q.ask == "which":
            return _IS[q.about].format(q.value)
        if q.about == "state":
            for (_, after), (_, said) in _CHANGE.items():
                if after == q.value:
                    return said
        return f"{_IS[q.about].format(q.value)} now and was not before"

    def _what(self, q: Question, known: dict[str, dict[About, str]], at: int) -> str:
        thing = str(q.thing)
        if thing not in known:
            raise ValueError(f"{thing} is not in the picture")
        if q.about not in _WHAT:
            raise ValueError(f"there is no plain way to ask for the {q.about} of a thing")
        if q.about not in known[thing]:
            raise ValueError(f"nothing shows or says the {q.about} of {thing}")
        if known[thing][q.about] == _NONE:
            raise ValueError(f"nothing on {thing} is broken")
        self._name(thing, q.about, known, at)
        return known[thing][q.about]

    def _name(self, thing: str, asked: About, known: dict[str, dict[About, str]], at: int) -> str:
        """Words that can only mean this thing and do not give the answer: "the child", "the broken table"."""
        kind = self.moments[at].things()[thing].props["kind"]
        others = [t for t in self._of_kind(kind, at) if t != thing]
        if not others:
            return f"the {kind}"
        for about in ("colour", "state", "material", "doing"):
            value = known[thing].get(about)
            if about == asked or not value:
                continue
            if all(about in known[t] and self._means(known[t][about]) != self._means(value) for t in others):
                return (
                    f"the {value} {kind}"
                    if about in ("colour", "state")
                    else f"the {kind} that {_IS[about].format(value)}"
                )
        raise ValueError(f"nothing but the answer tells {thing} from the other {kind}")
