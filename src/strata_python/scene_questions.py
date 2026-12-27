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

Also supports:
- Spatial relations (`inside`, `on_top`, `touching`, `on_floor`) and container occlusion (`closed`/`locked` containers
  hide visual facts of things inside them unless previously seen or explicitly told).
- Concept-level world-fact grounding (`world`: mapping of kind -> `strata_python.clients.taxonomy.WorldFacts`) for
  comparative `size`/`mass` questions, `affordance` questions, and locked-state preconditions (`can_open`).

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

from strata_python.clients.taxonomy import WorldFacts
from strata_python.scene import Node, Scene

__all__ = ["About", "Moment", "Question", "Refusal", "RelationKind", "SpatialRelation", "Telling", "Told"]

BaseAbout = Literal["colour", "state", "part", "material", "doing"]
About = Literal["colour", "state", "part", "material", "doing", "size", "mass", "affordance", "relation"]
RelationKind = Literal["inside", "on_top", "touching", "on_floor"]

_BASE_ABOUT: tuple[BaseAbout, ...] = get_args(BaseAbout)
_UNSEEN = frozenset({"material"})
_OCCLUDED_STATES = frozenset({"closed", "locked"})
# What stays true in a later moment that does not say otherwise. A broken thing may have been mended since.
_LASTING = frozenset({"colour", "material"})
_NONE = ""  # known to have none: a whole table has no broken part

_IS: dict[str, str] = {
    "colour": "is {}",
    "state": "is {}",
    "part": "has a broken {}",
    "material": "is made of {}",
    "doing": "is {}",
    "affordance": "is {}",
    "relation": "is {}",
}
_WHAT: dict[str, str] = {
    "colour": "What colour is {}?",
    "part": "Which part of {} is broken?",
    "material": "What is {} made of?",
    "doing": "What is {} doing?",
}
_CHANGE: dict[tuple[str, str], tuple[str, str]] = {
    ("broken", "whole"): ("mend", "was mended"),
    ("whole", "broken"): ("break", "got broken"),
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Told(_Frozen):
    """Something said or read to the learner about one thing in the scene."""

    thing: str
    about: BaseAbout
    value: str = Field(min_length=1, max_length=40)


class SpatialRelation(_Frozen):
    """A spatial relation observed in one moment (`inside`, `on_top`, `touching`, or `on_floor`)."""

    subject: str
    relation: RelationKind
    target: str | None = None

    @model_validator(mode="after")
    def _check(self) -> SpatialRelation:
        if self.relation == "on_floor":
            if self.target is not None:
                raise ValueError("on_floor takes no target")
        elif not self.target:
            raise ValueError(f"{self.relation} requires a target")
        elif self.target == self.subject:
            raise ValueError(f"{self.subject} cannot be {self.relation} itself")
        return self


class Moment(_Frozen):
    """One picture and what is told with it. A thing keeps its node id from one moment to the next."""

    scene: Scene
    shows: Mapping[str, Mapping[BaseAbout, str]] = Field(default_factory=dict)
    told: tuple[Told, ...] = ()
    relations: tuple[SpatialRelation, ...] = ()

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
        for rel in self.relations:
            if rel.subject not in things:
                raise ValueError(f"{rel.subject} is in a relation and not in the scene")
            if rel.target is not None and rel.target not in things:
                raise ValueError(f"{rel.target} is in a relation and not in the scene")
        self.facts()
        return self

    def facts(self) -> dict[str, dict[BaseAbout, str]]:
        """What this moment alone says of each thing. What is missing is not known."""
        out: dict[str, dict[BaseAbout, str]] = {}
        for ident, node in self.things().items():
            known: dict[BaseAbout, str] = {}
            if "art" in node.props:
                known |= self.shows.get(ident, {})
            else:
                known["state"] = node.props.get("state") or "whole"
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

    def told_facts(self) -> dict[str, dict[BaseAbout, str]]:
        """Explicitly told facts in this moment alone (remain known even when a thing is occluded)."""
        out: dict[str, dict[BaseAbout, str]] = {}
        for t in self.told:
            out.setdefault(t.thing, {})[t.about] = t.value
        return out


class Question(_Frozen):
    """`which` asks for the thing of a `kind` that a fact is true of, `what` for a fact of one `thing`, `changed` for
    the thing of a `kind` whose fact became `value` since the moment before, and `compare` compares world `size` or
    `mass` across `things` (or all things of `kind`)."""

    ask: Literal["which", "what", "changed", "compare"]
    about: About
    kind: str | None = None
    thing: str | None = None
    things: tuple[str, ...] | None = None
    value: str | None = None
    moment: int = Field(default=-1, ge=-1)

    @model_validator(mode="after")
    def _check(self) -> Question:
        if self.ask == "what":
            if self.thing is None or self.kind is not None or self.value is not None or self.things is not None:
                raise ValueError("`what` takes a thing; `which` and `changed` take a kind and a value")
        elif self.ask == "compare":
            if self.value is None or self.thing is not None or (self.kind is None) == (self.things is None):
                raise ValueError("`compare` takes a value and either kind or things")
            if self.about not in ("size", "mass"):
                raise ValueError("`compare` supports only about='size' or about='mass'")
        else:
            if self.about in ("size", "mass"):
                raise ValueError(f"{self.about!r} is only valid for ask='compare'")
            if self.kind is None or self.value is None or self.thing is not None or self.things is not None:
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
    world: Mapping[str, WorldFacts] = Field(default_factory=dict)
    min_ratio: float = Field(default=2.0, gt=1.0)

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

    def _occluded_in(self, moment: Moment, state_by_thing: Mapping[str, Mapping[BaseAbout, str]]) -> set[str]:
        occluded: set[str] = set()
        changed = True
        while changed:
            changed = False
            for rel in moment.relations:
                if rel.relation == "inside" and rel.target is not None and rel.subject not in occluded:
                    container_state = state_by_thing.get(rel.target, {}).get("state", "")
                    if rel.target in occluded or container_state in _OCCLUDED_STATES:
                        occluded.add(rel.subject)
                        changed = True
        return occluded

    def is_visible(self, moment: int, thing: str) -> bool:
        """Whether `thing` is visually observable in `moment` (not inside a closed or locked container)."""
        at = self._index(moment)
        m = self.moments[at]
        if thing not in m.things():
            raise ValueError(f"{thing} is not in the picture")
        return thing not in self._occluded_in(m, m.facts())

    def can_open(self, moment: int, thing: str) -> tuple[bool, str | None]:
        """Whether `thing` can be opened right now, accounting for `openable` affordance and `locked`/`open` state."""
        at = self._index(moment)
        m = self.moments[at]
        things = m.things()
        if thing not in things:
            return False, f"{thing} is not in the picture"
        kind = things[thing].props["kind"]
        facts = self.world.get(kind)
        if facts is None:
            return False, f"no world facts are known for {kind}"
        if "openable" not in facts.affordances:
            return False, f"{thing} is not openable"
        state = self.known(at).get(thing, {}).get("state", "")
        if not state:
            return False, f"the state of {thing} is not known"
        if state == "locked":
            return False, f"{thing} is locked"
        if state == "open":
            return False, f"{thing} is already open"
        return True, None

    def known(self, moment: int) -> dict[str, dict[BaseAbout, str]]:
        """What the learner knows of each thing in this picture, with lasting facts recalled from earlier moments and
        visual facts suppressed for things occluded inside closed/locked containers."""
        lasting: dict[str, dict[BaseAbout, str]] = {}
        facts: dict[str, dict[BaseAbout, str]] = {}
        for m in self.moments[: self._index(moment) + 1]:
            raw = m.facts()
            told = m.told_facts()
            occluded = self._occluded_in(m, raw)
            next_facts: dict[str, dict[BaseAbout, str]] = {}
            for ident, cur in raw.items():
                visible = told.get(ident, {}) if ident in occluded else cur
                next_facts[ident] = lasting.get(ident, {}) | visible
            facts = next_facts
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
        if q.ask == "compare":
            return self._compare(q, at)
        if q.ask == "what":
            return self._what(q, known, at)
        things = self._of_kind(str(q.kind), at)
        if not things:
            raise ValueError(f"there is no {q.kind}")
        if len(things) == 1:
            raise ValueError(f"there is only one {q.kind}, so there is nothing to choose")
        if q.about == "affordance":
            true = self._matching_affordance(q, things, known, at)
        elif q.about == "relation":
            true = self._matching_relation(q, things, known, at)
        else:
            true = self._true(q, things, known, _IS[q.about].format(q.value))
        if q.ask == "changed":
            if at == 0:
                raise ValueError("nothing came before the first picture")
            if gone := [t for t in things if t not in self.moments[at - 1].things()]:
                raise ValueError(f"{gone[0]} was not in the picture before")
            prev_known = self.known(at - 1)
            if q.about == "affordance":
                already = self._matching_affordance(q, things, prev_known, at - 1)
            elif q.about == "relation":
                already = self._matching_relation(q, things, prev_known, at - 1)
            else:
                already = self._true(q, things, prev_known, f"{_IS[q.about].format(q.value)} in the picture before")
            true = [t for t in true if t not in already]
        said = self._said(q, known, at)
        if not true:
            raise ValueError(f"no {q.kind} {said}")
        if len(true) == len(things):
            raise ValueError(f"every {q.kind} {said}")
        if len(true) > 1:
            raise ValueError(f"more than one {q.kind} {said}")
        return true[0]

    def text(self, q: Question) -> str:
        """The question in plain words. Ask `problem` first: this raises where that has something to say."""
        self.answer(q)
        if q.ask == "compare":
            target = q.kind if q.kind is not None else "thing"
            return f"Which {target} is {q.value}?"
        at = self._index(q.moment)
        known = self.known(at)
        if q.ask != "what":
            return f"Which {q.kind} {self._said(q, known, at)}?"
        return _WHAT[q.about].format(self._name(str(q.thing), q.about, known, at))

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

    def _compare(self, q: Question, at: int) -> str:
        scene_things = self.moments[at].things()
        ids = list(q.things) if q.things is not None else self._of_kind(str(q.kind), at)
        if len(ids) < 2:
            raise ValueError("need at least two things to compare")
        values: list[tuple[str, float]] = []
        measures: set[str] = set()
        for ident in ids:
            if ident not in scene_things:
                raise ValueError(f"{ident} is not in the picture")
            kind = scene_things[ident].props["kind"]
            facts = self.world.get(kind)
            if facts is None:
                raise ValueError(f"no world facts are known for {ident}")
            if q.about == "size":
                if facts.size_m is None or facts.size_m <= 0:
                    raise ValueError(f"the size of {ident} is not known")
                measures.add(facts.measure or "size")
                values.append((ident, facts.size_m))
            else:
                if "immovable" in facts.affordances or facts.mass_kg is None or facts.mass_kg <= 0:
                    raise ValueError(f"the movable mass of {ident} is not known")
                values.append((ident, facts.mass_kg))
        if q.about == "size" and len(measures) > 1:
            raise ValueError("cannot compare sizes with different measures")
        want_max = (q.about == "size" and q.value == "bigger") or (q.about == "mass" and q.value == "heavier")
        want_min = (q.about == "size" and q.value == "smaller") or (q.about == "mass" and q.value == "lighter")
        if not (want_max or want_min):
            raise ValueError(f"{q.value!r} is not a valid {q.about} comparison")
        ordered = sorted(values, key=lambda pair: pair[1], reverse=want_max)
        best_id, best_val = ordered[0]
        second_val = ordered[1][1]
        ratio = best_val / second_val if want_max else second_val / best_val
        if ratio < self.min_ratio:
            raise ValueError(f"{q.about}s are too close to compare")
        return best_id

    def _matching_affordance(
        self, q: Question, things: list[str], known: dict[str, dict[BaseAbout, str]], at: int
    ) -> list[str]:
        scene_things = self.moments[at].things()
        value = str(q.value)
        matched: list[str] = []
        for ident in things:
            kind = scene_things[ident].props["kind"]
            facts = self.world.get(kind)
            if facts is None:
                raise ValueError(f"nothing says whether {ident} is {value}")
            has = value in facts.affordances
            if has and value == "openable":
                state = known.get(ident, {}).get("state", "")
                if not state:
                    raise ValueError(f"nothing shows or says whether {ident} is locked")
                if state == "locked":
                    has = False
            if has:
                matched.append(ident)
        return matched

    def _matching_relation(
        self, q: Question, things: list[str], known: dict[str, dict[BaseAbout, str]], at: int
    ) -> list[str]:
        m = self.moments[at]
        rel_name, sep, target = str(q.value).partition(":")
        if sep:
            if target not in m.things():
                raise ValueError(f"no {q.kind} {self._said(q, known, at, raw_target=True)}")
            self._name(target, q.about, known, at)
        matched: list[str] = []
        for rel in m.relations:
            if rel.subject not in things or rel.relation != rel_name:
                continue
            if sep and rel.target != target:
                continue
            if rel.subject not in matched:
                matched.append(rel.subject)
        return matched

    def _possible(self) -> Iterator[Question]:
        said = [known for i in range(len(self.moments)) for known in self.known(i).values()]
        for i, m in enumerate(self.moments):
            kinds = dict.fromkeys(n.props["kind"] for n in m.things().values())
            for about in _BASE_ABOUT:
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
        return self.meanings.get(word, word)

    def _of_kind(self, kind: str, at: int) -> list[str]:
        things = self.moments[at].things()
        return [i for i, n in things.items() if self._means(n.props["kind"]) == self._means(kind)]

    def _true(self, q: Question, things: list[str], known: dict[str, dict[BaseAbout, str]], said: str) -> list[str]:
        if q.about not in _BASE_ABOUT:
            raise ValueError(f"cannot ask which {q.kind} by {q.about}")
        about = q.about
        for t in things:
            if about not in known[t]:
                raise ValueError(f"nothing shows or says whether {t} {said}")
        return [t for t in things if self._means(known[t][about]) == self._means(str(q.value))]

    def _said(
        self,
        q: Question,
        known: dict[str, dict[BaseAbout, str]],
        at: int,
        *,
        raw_target: bool = False,
    ) -> str:
        if q.about == "relation":
            rel_name, sep, target = str(q.value).partition(":")
            if sep:
                desc = (
                    target
                    if raw_target or target not in self.moments[at].things()
                    else self._name(target, q.about, known, at)
                )
                prep = "of" if rel_name == "on_top" else ""
                base = (
                    f"is {rel_name.replace('_', ' ')} {prep} {desc}"
                    if prep
                    else f"is {rel_name.replace('_', ' ')} {desc}"
                )
            else:
                base = f"is {rel_name.replace('_', ' ')}"
            return base if q.ask == "which" else f"{base} now and was not before"
        base = _IS[q.about].format(q.value)
        if q.ask == "which":
            return base
        if q.about == "state":
            for (_, after), (_, said) in _CHANGE.items():
                if after == q.value:
                    return said
        return f"{base} now and was not before"

    def _what(self, q: Question, known: dict[str, dict[BaseAbout, str]], at: int) -> str:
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

    def _name(self, thing: str, asked: About, known: dict[str, dict[BaseAbout, str]], at: int) -> str:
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
