"""The lesson model: a read-aloud text of true claims, each with a source, and the checks that keep it honest.

A lesson (learning-research `exercises/lessons/README.md`) is a `ReadAloudText` whose facts are true of the world, not of
a story. Its unit is the **claim**: one statement the learner should keep, with where it comes from, the words a round
needs, the sentences that state it, plausible wrong versions (`Contrast`) and new instances the text never shows
(`Example`). Rounds are derived from these by code, as a story's are from its structure, and a lesson credits its skill
only through rounds, with at least one on an example it never showed (`coverage`).

    pack = load_pack("lessons.json")        # .json or .toml, checked on load: ReadAloudError names the first problem
    lesson = pack.lessons[0]
    problems(lesson)                        # what is wrong with it, each as a sentence naming where
    support(lesson)                         # which round kinds it can feed
    coverage(lesson)                        # per claim: the ways it is tested and whether that is enough

Why it is shaped this way:

- **Same base, own content.** The header, sentences, codec and pack file reading and writing are
  `strata_python.readaloud`'s, shared with stories, so a lesson loads, dumps and describes itself the same way. The
  pack rules (version, duplicate ids, checked write, schema) are `readaloud`'s too, called with this module's names.
- **A source on every claim.** A lesson is checked against sources, never against a model's memory: a claim with no
  source is a problem, and `status` stays `draft` until a person has checked each claim against its source.
- **Wording is checked by code.** Each `must_say` phrase has to appear in the sentences that state the claim, and every
  sentence has to state a claim, so the text cannot say a thing the spec does not list.
- **No diagram here.** A lesson's optional diagram brief is its own task and data; this module holds the text side.
- **Levels are names**, never ages; **no personal data**.

Standard library only.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from strata_python.readaloud import (
    BLANK,
    CannotBuild,
    Card,
    Item,
    ReadAloudError,
    ReadAloudText,
    cover,
    decode,
    dump_pack_checked,
    dupes,
    encode,
    pack_from_data,
    pack_schema,
    read_pack_file,
    shuffled,
    swap_word,
    text_problems,
    word_in,
)

__all__ = [
    "MAX_SECONDARY_SKILLS",
    "PACK_VERSION",
    "ROUND_KINDS",
    "Claim",
    "ClaimCover",
    "ClaimKind",
    "Contrast",
    "Example",
    "Lesson",
    "Pack",
    "Support",
    "coverage",
    "derive_all",
    "detail_item",
    "dump_pack",
    "gap_item",
    "json_schema",
    "load_pack",
    "order_item",
    "pack_from_dict",
    "pack_to_dict",
    "problems",
    "support",
    "supports",
    "transfer_item",
    "true_false_item",
    "validate",
]

PACK_VERSION = 1
MAX_SECONDARY_SKILLS = 2

ClaimKind = Literal["name", "property", "part-of", "needs", "cause", "before-after", "compare", "rule"]


@dataclass(frozen=True)
class Claim:
    """One true statement the learner should keep. `source` is where it comes from (a curriculum provenance or a named
    reference), `must_say` the phrases the sentences that state it have to contain, `evidence` those sentence ids."""

    id: str
    kind: ClaimKind
    text: str
    source: str
    must_say: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Contrast:
    """One or two plausible wrong versions of a claim: the distractors and the near-miss falsehoods of its rounds.
    `misconception` names the misconception node they come from, when there is one."""

    claim: str
    wrong: tuple[str, ...]
    misconception: str | None = None


@dataclass(frozen=True)
class Example:
    """A new instance of a claim (a bean, where the text spoke of a seed). `shown` is whether the lesson says it; one
    that is not shown is held out, and a round on it is the transfer check."""

    id: str
    claim: str
    text: str
    shown: bool = False
    picture: str | None = None


@dataclass(frozen=True)
class Lesson(ReadAloudText):
    """A read-aloud text of claims about the world. `skill` is the one primary skill it credits and `also` at most two
    secondary ones, all ids from the skill graph; every field after the header has a default so a loop can build a
    half-finished candidate and `problems` lists everything wrong with it."""

    skill: str = ""
    also: tuple[str, ...] = ()
    claims: tuple[Claim, ...] = ()
    contrasts: tuple[Contrast, ...] = ()
    examples: tuple[Example, ...] = ()


@dataclass(frozen=True)
class Pack:
    """A pack file: lessons that go together. `version` is the file format's."""

    lessons: tuple[Lesson, ...]
    version: int = PACK_VERSION


def json_schema() -> dict[str, Any]:
    """The pack file as a JSON Schema (draft 2020-12), written from the same type hints the loader reads."""
    return pack_schema(Pack, "Lesson pack", PACK_VERSION)


# --- validation -------------------------------------------------------------------------------------------------------


def problems(lesson: Lesson) -> list[str]:
    """Everything wrong with a lesson, each as a sentence naming where; empty when it is sound. A field of the wrong
    type is reported alone, since the rest reads those fields."""
    try:  # what `dump_pack` would refuse, so `validate` and the file agree
        decoded = decode(Lesson, encode(lesson), "lesson")
    except ReadAloudError as e:
        return [str(e)]
    if decoded != lesson:  # a plain dict where a `Claim` belongs encodes fine, but reading it by attribute would crash
        return ["lesson: a field holds a value of the wrong type (a nested record is not the dataclass it should be)"]
    out = text_problems(lesson, "lesson")
    sentences = {s.id: s.text.lower() for s in lesson.sentences}
    claims = {c.id for c in lesson.claims}
    out.extend(f"claim id {d!r} is used more than once" for d in dupes([c.id for c in lesson.claims]))
    out.extend(f"example id {d!r} is used more than once" for d in dupes([e.id for e in lesson.examples]))
    if not lesson.skill:
        out.append("a lesson names the one skill it credits")
    if lesson.skill in lesson.also:
        out.append(f"skill {lesson.skill!r} is also listed as a secondary skill")
    out.extend(f"secondary skill {d!r} is listed more than once" for d in dupes(list(lesson.also)))
    if len(lesson.also) > MAX_SECONDARY_SKILLS:
        out.append(f"a lesson credits at most {MAX_SECONDARY_SKILLS} secondary skills, not {len(lesson.also)}")
    if not lesson.claims:
        out.append("a lesson needs at least one claim")
    stated: set[str] = set()
    for c in lesson.claims:
        if not c.source.strip():
            out.append(f"claim {c.id!r}: no source")
        if not c.text.strip():
            out.append(f"claim {c.id!r}: no text")
        out.extend(f"claim {c.id!r}: a blank must_say phrase" for p in c.must_say if not p.strip())
        if not c.evidence:
            out.append(f"claim {c.id!r}: no sentence states it")
        missing = [r for r in c.evidence if r not in sentences]
        out.extend(f"claim {c.id!r} evidence: no sentence {r!r}" for r in missing)
        stated.update(c.evidence)
        said = " ".join(sentences.get(r, "") for r in c.evidence)
        out.extend(f"claim {c.id!r}: its sentences do not say {p!r}" for p in c.must_say if p.lower() not in said)
    out.extend(f"sentence {s.id!r} states no claim" for s in lesson.sentences if s.id not in stated)
    for k in lesson.contrasts:
        if k.claim not in claims:
            out.append(f"contrast: no claim {k.claim!r}")
        if not 1 <= len(k.wrong) <= 2:
            out.append(f"contrast on {k.claim!r}: one or two wrong versions, not {len(k.wrong)}")
        out.extend(f"contrast on {k.claim!r}: a blank wrong version" for w in k.wrong if not w.strip())
        text = next((c.text.strip().lower() for c in lesson.claims if c.id == k.claim), None)
        out.extend(f"contrast on {k.claim!r}: {w!r} is the claim itself" for w in k.wrong if w.strip().lower() == text)
    out.extend(f"example {e.id!r}: no claim {e.claim!r}" for e in lesson.examples if e.claim not in claims)
    out.extend(f"example {e.id!r}: no text" for e in lesson.examples if not e.text.strip())
    return out


def validate(lesson: Lesson) -> Lesson:
    """Return the lesson if it has no problems, else raise `ReadAloudError` with the first (and a count of the rest)."""
    found = problems(lesson)
    if found:
        more = f" (and {len(found) - 1} more)" if len(found) > 1 else ""
        raise ReadAloudError(f"lesson {lesson.id!r}: {found[0]}{more}")
    return lesson


# --- round items derived from a lesson, and which rounds it can feed ---------------------------------------------------
#
# The items are the story rounds' own (`readaloud.Item`, `Card`, `CannotBuild`, the same blanking and shuffling), derived
# from claims, contrasts and examples. Which rounds a lesson can feed is decided by trying to build them, so what
# `support` says and what the builders do cannot disagree. A cause claim has no round of its own yet (there is no
# structure to blank a reason from), so it is tested through the others until `why` is derivable.

ROUND_KINDS: tuple[str, ...] = ("detail", "truefalse", "gap", "order", "transfer")

# Rounds that ask a claim of an example the text never showed; the others ask what was heard.
_HELD_OUT = frozenset({"transfer"})


def _claim(lesson: Lesson, claim: str | None) -> Claim:
    found = next((c for c in lesson.claims if c.id == claim), None) if claim else None
    if found is None:
        raise CannotBuild(f"no claim {claim!r}")
    return found


def _text_of(lesson: Lesson, claim: Claim) -> str:
    """The sentences that state a claim, joined: what a gap blanks a word out of."""
    return " ".join(s.text for s in lesson.sentences if s.id in claim.evidence)


def _wrongs(lesson: Lesson, c: Claim) -> list[str]:
    """What a claim is not: its wrong versions, then the lesson's other claims, each once and never the claim itself."""
    wrong = [w for k in lesson.contrasts if k.claim == c.id for w in k.wrong]
    wrong += [o.text for o in lesson.claims if o.id != c.id]
    return list(dict.fromkeys(w for w in wrong if w.strip().lower() != c.text.strip().lower()))


def _picks(c: Claim, wrong: list[str], prompt: str, round_: str, seed: int) -> Item:
    cards = shuffled((Card("right", c.text), *(Card(f"w{i}", w) for i, w in enumerate(wrong[:3]))), seed)
    return Item(round_, prompt, tuple(cards), ("right",), c.evidence)


def detail_item(lesson: Lesson, claim: str, *, seed: int = 0) -> Item:
    """Which did the lesson say: the claim among wrong versions, its own first and then other claims'. Never another claim
    as it stands, which the lesson said too and so would be a second right answer."""
    c = _claim(lesson, claim)
    said = {o.text.strip().lower() for o in lesson.claims} | {s.text.strip().lower() for s in lesson.sentences}
    own = [w for k in lesson.contrasts if k.claim == c.id for w in k.wrong]
    others = [w for k in lesson.contrasts if k.claim != c.id for w in k.wrong]
    wrong = list(dict.fromkeys(w for w in (*own, *others) if w.strip().lower() not in said))
    if not wrong:
        raise CannotBuild("needs a contrast: a wrong version of a claim, which the lesson did not say")
    return _picks(c, wrong, "Which did the lesson say?", "detail", seed)


def true_false_item(lesson: Lesson, claim: str, *, truth: bool = True) -> Item:
    """True or not true: the claim as written, or its first wrong version."""
    c = _claim(lesson, claim)
    # a wrong version that is another claim's text is true in this lesson, so it cannot be keyed False
    taught = {o.text.strip().lower() for o in lesson.claims}
    wrong = next(
        (w for k in lesson.contrasts if k.claim == c.id for w in k.wrong if w.strip().lower() not in taught), None
    )
    if wrong is None:
        raise CannotBuild("needs a contrast with a wrong version of a claim")
    return Item(
        "truefalse", c.text if truth else wrong, (Card("true", "True"), Card("false", "False")), truth, c.evidence
    )


def gap_item(lesson: Lesson, claim: str, *, seed: int = 0) -> Item:
    """Fill the gap: the claim's sentences with its first `must_say` phrase taken out wherever it is said (said as `BLANK`, so no copy of the answer stays readable); the key is that
    phrase among the other claims' phrases."""
    c = _claim(lesson, claim)
    text = _text_of(lesson, c)
    phrase = next((p for p in c.must_say if word_in(p, text)), None)
    if phrase is None:
        raise CannotBuild("needs a claim with a phrase a round can blank out (`must_say`) in its sentences")
    others = list(
        dict.fromkeys(p for o in lesson.claims if o.id != c.id for p in o.must_say if p.lower() != phrase.lower())
    )
    if not others:
        raise CannotBuild("needs another claim with a phrase to offer as a wrong answer")
    cards = (Card("right", phrase), *(Card(f"w{i}", w) for i, w in enumerate(shuffled(others, seed)[:3])))
    return Item(
        "gap", f"Which word was missing? {swap_word(text, phrase, BLANK, count=0)}", cards, ("right",), c.evidence
    )


def order_item(lesson: Lesson, *, n: int = 4, seed: int = 0) -> Item:
    """Put the steps in order: the before-after claims, in the order the lesson says them, shuffled."""
    steps = [c for c in lesson.claims if c.kind == "before-after"]
    if len(steps) < 3:
        raise CannotBuild("needs three or more before-after claims to put in order")
    at = {s.id: i for i, s in enumerate(lesson.sentences)}
    steps.sort(key=lambda c: min((at.get(e, len(at)) for e in c.evidence), default=len(at)))
    steps = steps[:n]
    cards = tuple(shuffled([Card(c.id, c.text) for c in steps], seed))
    return Item(
        "order",
        "Put these in order.",
        cards,
        tuple(c.id for c in steps),
        tuple(dict.fromkeys(e for c in steps for e in c.evidence)),
    )


def transfer_item(lesson: Lesson, claim: str, *, seed: int = 0) -> Item:
    """Not in the lesson: an example the lesson never showed, and which of the lesson's claims it shows. The answer
    depends on the new instance, so a learner cannot pass it from the claims alone."""
    c = _claim(lesson, claim)
    ex = next((e for e in lesson.examples if e.claim == c.id and not e.shown), None)
    if ex is None:
        raise CannotBuild("needs an example the lesson never shows (`shown` false) of one of its claims")
    wrong = _wrongs(lesson, c)
    if not wrong:
        raise CannotBuild("needs two or more claims, or a wrong version, to tell the example from")
    return _picks(c, wrong, f"{ex.text} Which did the lesson say that shows?", "transfer", seed)


# One builder per kind that asks a single claim; each takes the lesson, the claim id and a seed.
_BUILDERS: dict[str, Callable[[Lesson, str, int], Item]] = {
    "detail": lambda lesson, claim, seed: detail_item(lesson, claim, seed=seed),
    "truefalse": lambda lesson, claim, seed: true_false_item(lesson, claim),
    "gap": lambda lesson, claim, seed: gap_item(lesson, claim, seed=seed),
    "transfer": lambda lesson, claim, seed: transfer_item(lesson, claim, seed=seed),
}


def _ways(lesson: Lesson, claim: Claim) -> set[str]:
    """The round kinds that can test one claim: each builder is tried, so this is what the rounds can really do."""
    out: set[str] = set()
    for kind, build in _BUILDERS.items():
        try:
            build(lesson, claim.id, 0)
        except CannotBuild:
            continue
        out.add(kind)
    with contextlib.suppress(CannotBuild):
        # order_item keeps only the first few steps, so only those claims are tested in sequence
        if claim.kind == "before-after" and claim.id in order_item(lesson).key:
            out.add("order")
    return out


@dataclass(frozen=True)
class Support:
    """Whether a lesson can feed a round kind and, when it cannot, the one thing it lacks."""

    ok: bool
    reason: str = ""


def supports(lesson: Lesson, round_kind: str) -> Support:
    """Can `lesson` feed `round_kind`? Decided by building it, with the first missing piece as the reason."""
    if round_kind not in ROUND_KINDS:
        raise ValueError(f"unknown round kind {round_kind!r}; one of {', '.join(ROUND_KINDS)}")
    reason = "needs at least one claim"
    for c in lesson.claims:
        try:
            order_item(lesson) if round_kind == "order" else _BUILDERS[round_kind](lesson, c.id, 0)
        except CannotBuild as e:
            reason = str(e)
            continue
        return Support(True)
    return Support(False, reason)


def support(lesson: Lesson) -> dict[str, bool]:
    """Which round kinds the lesson can feed: `supports` for every kind."""
    return {k: supports(lesson, k).ok for k in ROUND_KINDS}


def derive_all(lesson: Lesson, *, seed: int = 0) -> dict[str, tuple[Item, ...]]:
    """Every item the lesson can make, by round kind: one per claim that can feed the kind, and for `truefalse` also
    the false version where a wrong version exists, so two per claim (order makes one for the lesson). Shuffles take `seed`, so the same lesson and seed give the same items."""
    out: dict[str, list[Item]] = {}
    for c in lesson.claims:
        for kind, build in _BUILDERS.items():
            with contextlib.suppress(CannotBuild):
                out.setdefault(kind, []).append(build(lesson, c.id, seed))
    for c in lesson.claims:  # the other answer of each true-or-false: a wrong version to say False to
        with contextlib.suppress(CannotBuild):
            out.setdefault("truefalse", []).append(true_false_item(lesson, c.id, truth=False))
    with contextlib.suppress(CannotBuild):
        out["order"] = [order_item(lesson, seed=seed)]
    return {k: tuple(v) for k, v in out.items()}


@dataclass(frozen=True)
class ClaimCover:
    """How one claim is tested: `rounds` every kind that can ask it, `held_out` those on an example never shown, and
    `problem` when there are fewer than two kinds or none is held out."""

    claim: str
    rounds: tuple[str, ...]
    held_out: tuple[str, ...]
    problem: str = ""


def coverage(lesson: Lesson) -> tuple[ClaimCover, ...]:
    """For every claim, the ways it is tested and whether that is enough (at least two, one on a new example); the rule
    is `readaloud.cover`, the same as for a story's facts.

    Reported, never enforced: a claim with a problem is a finding for the author to fix or to accept. Hearing a lesson is
    not evidence of learning, so a claim only ever asked about what was heard is one the learner could pass by
    remembering the wording."""
    out: list[ClaimCover] = []
    for c in lesson.claims:
        k = cover(_ways(lesson, c), _HELD_OUT, new_form="of an example the lesson never showed")
        out.append(ClaimCover(c.id, k.rounds, k.held_out, k.problem))
    return tuple(out)


# --- pack files -------------------------------------------------------------------------------------------------------


def pack_from_dict(data: Mapping[str, Any]) -> Pack:
    """Build and check a pack from plain data (what JSON or TOML gave); `ReadAloudError` names the first problem."""
    return pack_from_data(Pack, data, items="lessons", noun="lesson", version=PACK_VERSION, check=validate)


def pack_to_dict(pack: Pack) -> dict[str, Any]:
    """The pack as plain data, fields at their default left out; `pack_from_dict` reads it back."""
    return encode(pack)


def load_pack(path: str | Path) -> Pack:
    """Read a `.json` or `.toml` pack file and check it."""
    return pack_from_dict(read_pack_file(path))


def dump_pack(pack: Pack, path: str | Path) -> None:
    """Write the pack as JSON (checked first, so a file on disk always loads); a `.toml` path is refused."""
    dump_pack_checked(pack, path, reload=pack_from_dict)
