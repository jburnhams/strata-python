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
  pack-level wrappers below mirror `stories.model`'s; folding both into one generic helper is a follow-up.
- **A source on every claim.** A lesson is checked against sources, never against a model's memory: a claim with no
  source is a problem, and `status` stays `draft` until a person has checked each claim against its source.
- **Wording is checked by code.** Each `must_say` phrase has to appear in the sentences that state the claim, and every
  sentence has to state a claim, so the text cannot say a thing the spec does not list.
- **No diagram here.** A lesson's optional diagram brief is its own task and data; this module holds the text side.
- **Levels are names**, never ages; **no personal data**.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from strata_python.readaloud import (
    ReadAloudError,
    ReadAloudText,
    decode,
    dupes,
    encode,
    read_pack_file,
    text_problems,
    type_schema,
    write_pack_file,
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
    "dump_pack",
    "json_schema",
    "load_pack",
    "pack_from_dict",
    "pack_to_dict",
    "problems",
    "support",
    "supports",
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
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Lesson pack",
        **type_schema(Pack),
    }
    schema["properties"]["version"] = {"const": PACK_VERSION}
    return schema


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


# --- which rounds a lesson can feed, and whether every claim is tested enough -----------------------------------------

ROUND_KINDS: tuple[str, ...] = ("detail", "truefalse", "gap", "why", "order", "transfer")

# Rounds that ask a claim of an example the text never showed; the others ask what was heard.
_HELD_OUT = frozenset({"transfer"})


@dataclass(frozen=True)
class Support:
    """Whether a lesson can feed a round kind and, when it cannot, the one thing it lacks."""

    ok: bool
    reason: str = ""


def _ways(lesson: Lesson, claim: Claim) -> set[str]:
    """The round kinds that can test one claim."""
    out: set[str] = set()
    if len(lesson.claims) >= 2:
        out.add("detail")  # the other claims are its wrong answers
    if any(k.claim == claim.id and k.wrong for k in lesson.contrasts):
        out.add("truefalse")
    if claim.must_say:
        out.add("gap")
    if claim.kind == "cause":
        out.add("why")
    if claim.kind == "before-after" and sum(c.kind == "before-after" for c in lesson.claims) >= 3:
        out.add("order")
    if any(e.claim == claim.id and not e.shown for e in lesson.examples):
        out.add("transfer")
    return out


def supports(lesson: Lesson, round_kind: str) -> Support:
    """Can `lesson` feed `round_kind`? Decided from structure alone, with the first missing piece as the reason."""
    if round_kind not in ROUND_KINDS:
        raise ValueError(f"unknown round kind {round_kind!r}; one of {', '.join(ROUND_KINDS)}")
    if any(round_kind in _ways(lesson, c) for c in lesson.claims):
        return Support(True)
    return Support(False, _LACKS[round_kind])


_LACKS = {
    "detail": "needs two or more claims, so each is the others' wrong answer",
    "truefalse": "needs a contrast with a wrong version of a claim",
    "gap": "needs a claim with a phrase a round can blank out (`must_say`)",
    "why": "needs a cause claim",
    "order": "needs three or more before-after claims to put in order",
    "transfer": "needs an example the lesson never shows (`shown` false) of one of its claims",
}


def support(lesson: Lesson) -> dict[str, bool]:
    """Which round kinds the lesson can feed: `supports` for every kind."""
    return {k: supports(lesson, k).ok for k in ROUND_KINDS}


@dataclass(frozen=True)
class ClaimCover:
    """How one claim is tested: `rounds` every kind that can ask it, `held_out` those on an example never shown, and
    `problem` when there are fewer than two kinds or none is held out."""

    claim: str
    rounds: tuple[str, ...]
    held_out: tuple[str, ...]
    problem: str = ""


def coverage(lesson: Lesson) -> tuple[ClaimCover, ...]:
    """For every claim, the ways it is tested and whether that is enough (at least two, one on a new example).

    Reported, never enforced: a claim with a problem is a finding for the author to fix or to accept. Hearing a lesson is
    not evidence of learning, so a claim only ever asked about what was heard is one the learner could pass by
    remembering the wording."""
    out: list[ClaimCover] = []
    for c in lesson.claims:
        rounds = tuple(sorted(_ways(lesson, c)))
        held = tuple(r for r in rounds if r in _HELD_OUT)
        problem = ""
        if len(rounds) < 2:
            problem = "tested by fewer than two round types"
        elif not held:
            problem = "no round asks it of an example the lesson never showed"
        out.append(ClaimCover(c.id, rounds, held, problem))
    return tuple(out)


# --- pack files -------------------------------------------------------------------------------------------------------


def pack_from_dict(data: Mapping[str, Any]) -> Pack:
    """Build and check a pack from plain data (what JSON or TOML gave); `ReadAloudError` names the first problem."""
    pack = decode(Pack, data, "pack")
    if pack.version != PACK_VERSION:
        raise ReadAloudError(f"pack.version: {pack.version} is not a version this code reads ({PACK_VERSION})")
    ids = [x.id for x in pack.lessons]
    if dupes(ids):
        raise ReadAloudError(f"pack: lesson id {dupes(ids)[0]!r} is used more than once")
    for lesson in pack.lessons:
        validate(lesson)
    return pack


def pack_to_dict(pack: Pack) -> dict[str, Any]:
    """The pack as plain data, fields at their default left out; `pack_from_dict` reads it back."""
    return encode(pack)


def load_pack(path: str | Path) -> Pack:
    """Read a `.json` or `.toml` pack file and check it."""
    return pack_from_dict(read_pack_file(path))


def dump_pack(pack: Pack, path: str | Path) -> None:
    """Write the pack as JSON (checked first, so a file on disk always loads); a `.toml` path is refused."""
    if Path(path).suffix != ".json":
        write_pack_file({}, path)
    pack_from_dict(pack_to_dict(pack))
    write_pack_file(pack_to_dict(pack), path)
