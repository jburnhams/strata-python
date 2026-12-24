"""The read-aloud text: what a story and a lesson share (a header, sentences with word times) and the one codec that
reads, writes and describes both.

A read-aloud text is a short, checked text spoken to a learner who does not read it, whose rounds are derived by code from
facts the text carries (learning-research `exercises/lessons/README.md`). A story's facts are invented and internal to it;
a lesson's are true of the world and each has a source. Everything else is the same, so it lives here once: the header
(`ReadAloudText`: id, title, level, status, sentences, brief, tags), the sentence and its word times, the problems every
text can have (`text_problems`), the type-hint-driven codec that loads, dumps and describes a pack of them, and the pack
file helpers. `strata_python.stories` builds on it today; a lessons module would add its own fields and checks.

Standard library only. Why it is shaped this way:

- **One codec for load, dump and schema**, driven by the type hints, so a new field is one line and the three cannot drift
  apart. Unknown keys are refused: a typo in a pack must not become a silently missing fact.
- **Frozen dataclasses and tuples**: a text is a value, so a loop that edits it makes a new one and the history of
  candidates is a list of values.
- **Levels are names** (`"early"`, `"year2"`), never ages. **No personal data**: names are in the text, never a learner.
- **One error class**, `ReadAloudError` (also exported as `stories.StoryError`, the same class), whose message says where
  (`stories[0].facts[2].evidence[0]`).
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import re
import tomllib
import types
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, cast, get_args, get_origin, get_type_hints

__all__ = [
    "BLANK",
    "CannotBuild",
    "Card",
    "Cover",
    "Item",
    "ReadAloudError",
    "ReadAloudText",
    "Sentence",
    "Status",
    "WordTiming",
    "cover",
    "decode",
    "dump_pack_checked",
    "dupes",
    "edge",
    "encode",
    "pack_from_data",
    "pack_schema",
    "read_pack_file",
    "shuffled",
    "swap_word",
    "text_problems",
    "type_schema",
    "word_in",
    "write_pack_file",
]

Status = Literal["draft", "reviewed", "approved"]


class ReadAloudError(ValueError):
    """A text or pack that does not fit the model; the message says where (`stories[0].facts[2].evidence[0]`)."""


@dataclass(frozen=True)
class WordTiming:
    """One spoken word: its text and where it starts and ends in the sentence's clip, in seconds."""

    word: str
    start: float
    end: float


@dataclass(frozen=True)
class Sentence:
    """One sentence of the text. `paragraph` groups sentences; `clips` and `words` are filled in by the build step
    (`stories.build`): the served names of the clips that say it, in order (usually one, two where a line ends in a
    word of its own), and each word's time on the timeline of those clips played end to end."""

    id: str
    text: str
    paragraph: str = "p1"
    words: tuple[WordTiming, ...] = ()
    clips: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReadAloudText:
    """The header and sentences every read-aloud text has. Only `id`, `title`, `level` and `sentences` are required.
    `status` is `draft` until a person has checked it; `level` is a named band, never an age; `brief` is what the text is
    about, as the author was given it."""

    id: str
    title: str
    level: str
    sentences: tuple[Sentence, ...]
    status: Status = "draft"
    language: str = "en-GB"
    theme: str | None = None
    brief: str | None = None
    tags: tuple[str, ...] = ()


def dupes(ids: list[str]) -> list[str]:
    """The ids used more than once, sorted."""
    return sorted({i for i in ids if ids.count(i) > 1})


def text_problems(text: ReadAloudText, label: str = "text") -> list[str]:
    """What is wrong with the header and sentences, each as a sentence naming where; `label` names the kind of text
    ("a story needs at least one sentence")."""
    out: list[str] = []
    if not text.sentences:
        out.append(f"a {label} needs at least one sentence")
    out.extend(f"sentence id {d!r} is used more than once" for d in dupes([s.id for s in text.sentences]))
    for s in text.sentences:
        prev = 0.0  # times run from the start of the sentence's clip, so none is before it
        for w in s.words:
            if w.start < prev or w.end < w.start:
                out.append(f"sentence {s.id!r}: word {w.word!r} has times out of order")
                break
            prev = w.end
    return out


# --- the codec: one walk over the type hints serves load, dump and schema --------------------------------------------

_T = TypeVar("_T")


def fail(path: str, message: str) -> ReadAloudError:
    return ReadAloudError(f"{path}: {message}")


def _is_union(tp: Any) -> bool:
    return get_origin(tp) in (types.UnionType, typing.Union)


def decode(tp: Any, value: Any, path: str) -> Any:
    if _is_union(tp):
        if value is None and type(None) in get_args(tp):
            return None
        errors: list[str] = []
        for alt in (
            a for a in get_args(tp) if a is not type(None)
        ):  # first alternative that fits, as the schema's anyOf
            try:
                return decode(alt, value, path)
            except ReadAloudError as e:
                errors.append(str(e))
        raise fail(path, "matches none of the allowed forms (" + "; ".join(errors) + ")")
    if get_origin(tp) is Literal:
        if value not in get_args(tp):
            raise fail(path, f"{value!r} is not one of {', '.join(map(repr, get_args(tp)))}")
        return value
    if get_origin(tp) is tuple:
        if not isinstance(value, list):
            raise fail(path, "expected a list")
        (item,) = get_args(tp)[:1]
        return tuple(decode(item, v, f"{path}[{i}]") for i, v in enumerate(cast("list[Any]", value)))
    if dataclasses.is_dataclass(tp):
        return decode_dataclass(cast("type[Any]", tp), value, path)
    if tp is bool:
        if not isinstance(value, bool):
            raise fail(path, "expected true or false")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise fail(path, "expected a whole number")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise fail(path, "expected a number")
        try:
            number = float(value)
        except OverflowError:  # a whole number too big for a float
            raise fail(path, "expected a finite number") from None
        if not math.isfinite(number):
            raise fail(path, "expected a finite number")  # NaN would also make a JSON file other tools refuse
        return number
    if tp is str:
        if not isinstance(value, str):
            raise fail(path, "expected text")
        return value
    raise TypeError(f"unsupported type {tp!r}")  # pragma: no cover  (a model bug, not bad input)


def decode_dataclass[T](cls: type[T], value: Any, path: str) -> T:
    if not isinstance(value, Mapping):
        raise fail(path, "expected an object")
    data = cast("Mapping[str, Any]", value)
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cast("Any", cls))}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise fail(path, f"unknown field {unknown[0]!r} (known: {', '.join(fields)})")
    kwargs: dict[str, Any] = {}
    for name, f in fields.items():
        if name in data:
            kwargs[name] = decode(hints[name], data[name], f"{path}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise fail(path, f"missing {name!r}")
    return cls(**kwargs)


def encode(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        out: dict[str, Any] = {}
        for f in dataclasses.fields(value):
            v = getattr(value, f.name)
            if f.default is not dataclasses.MISSING and v == f.default:
                continue  # left out when it is the default, so a pack file stays readable
            out[f.name] = encode(v)
        return out
    if isinstance(value, tuple):
        return [encode(v) for v in cast("tuple[Any, ...]", value)]
    return value


def type_schema(tp: Any) -> dict[str, Any]:
    if _is_union(tp):
        inner = [a for a in get_args(tp) if a is not type(None)]
        optional = [{"type": "null"}] if type(None) in get_args(tp) else []  # null only where decode takes None
        return {"anyOf": [*(type_schema(a) for a in inner), *optional]}
    if get_origin(tp) is Literal:
        return {"enum": list(get_args(tp))}
    if get_origin(tp) is tuple:
        return {"type": "array", "items": type_schema(get_args(tp)[0])}
    if dataclasses.is_dataclass(tp):
        hints = get_type_hints(tp)
        props: dict[str, Any] = {}
        required: list[str] = []
        for f in dataclasses.fields(tp):
            props[f.name] = type_schema(hints[f.name])
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                required.append(f.name)
        doc = (tp.__doc__ or "").strip().split("\n\n")[0].replace("\n", " ")
        return {"type": "object", "description": doc, "properties": props, "required": required,
                "additionalProperties": False}  # fmt: skip
    return {"type": {str: "string", int: "integer", float: "number", bool: "boolean"}[tp]}


# --- pack files -------------------------------------------------------------------------------------------------------


def read_pack_file(path: str | Path) -> Mapping[str, Any]:
    """The plain data in a `.json` or `.toml` pack file; `ReadAloudError` if it is neither or does not parse."""
    p = Path(path)
    try:
        if p.suffix == ".toml":
            data = tomllib.loads(p.read_text(encoding="utf-8"))
        elif p.suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            raise ReadAloudError(f"{p}: a pack is a .json or .toml file")
    except (json.JSONDecodeError, tomllib.TOMLDecodeError) as e:
        raise ReadAloudError(f"{p}: not valid {p.suffix[1:].upper()}: {e}") from e
    if not isinstance(data, dict):
        raise ReadAloudError(f"{p}: a pack is an object at the top level, not {type(data).__name__}")
    return cast("Mapping[str, Any]", data)


def write_pack_file(data: Mapping[str, Any], path: str | Path) -> None:
    """Write plain pack data as JSON (a `.toml` path is refused: TOML can be read, not written)."""
    if Path(path).suffix != ".json":
        raise ReadAloudError(f"{path}: packs are written as .json (TOML can be read, not written)")
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- the pack around a kind of text: one set of rules for stories and lessons ----------------------------------------


def pack_schema(pack_type: Any, title: str, version: int) -> dict[str, Any]:
    """A pack file as a JSON Schema (draft 2020-12), written from the same type hints the loader reads. `version` is
    what `pack_from_data` accepts, so an editor agrees with the loader."""
    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": title,
        **type_schema(pack_type),
    }
    schema["properties"]["version"] = {"const": version}
    return schema


def pack_from_data[T](
    pack_type: type[T], data: Mapping[str, Any], *, items: str, noun: str, version: int, check: Callable[[Any], object]
) -> T:
    """Build and check a pack from plain data (what JSON or TOML gave). `items` names the pack's tuple of texts, `noun`
    is what one is called in messages, `check` raises `ReadAloudError` for a text that has problems; the first problem
    found is the one raised, naming where."""
    pack: Any = decode(pack_type, data, "pack")  # the pack types all name `version` and their tuple of texts
    if pack.version != version:
        raise ReadAloudError(f"pack.version: {pack.version} is not a version this code reads ({version})")
    texts = cast("tuple[Any, ...]", getattr(pack, items))
    ids = [t.id for t in texts]
    if dupes(ids):
        raise ReadAloudError(f"pack: {noun} id {dupes(ids)[0]!r} is used more than once")
    for t in texts:
        check(t)
    return cast("T", pack)


def dump_pack_checked(pack: Any, path: str | Path, *, reload: Callable[[Mapping[str, Any]], Any]) -> None:
    """Write a pack as JSON, checked first by loading it back through `reload`, so a file on disk always loads. A
    `.toml` path is refused before the check, so a refused path says so even for a pack that has problems."""
    if Path(path).suffix != ".json":
        write_pack_file({}, path)
    data = encode(pack)
    reload(data)
    write_pack_file(data, path)


# --- the round kit: what an item derived from a story or a lesson is, and the rule for testing a fact twice ------------


class CannotBuild(ValueError):
    """The text lacks something the round needs; the message says what."""


@dataclass(frozen=True)
class Card:
    """One thing to pick, order or place: an id the answer is given in, the words on it and an optional picture."""

    id: str
    text: str
    picture: str | None = None


@dataclass(frozen=True)
class Item:
    """A derived round item: `prompt`, the `cards` to pick from, the `key` (shape by round: ids in order, `(id,)` for
    one pick, the bool of a true/false) and the `evidence` sentence ids a wrong answer can replay. `targets` are where
    cards go (a scene, a cause's effects)."""

    round: str
    prompt: str
    cards: tuple[Card, ...]
    key: Any
    evidence: tuple[str, ...]
    targets: tuple[Card, ...] = ()


BLANK = "beep"  # what a gap says for the missing word: a short sound that is not a word of any text


def shuffled[T](items: Sequence[T], seed: int) -> list[T]:
    """`items` in a seeded order that is not the given one (when there is more than one thing to shuffle)."""
    out = list(items)
    rng = random.Random(seed)  # noqa: S311 - a seeded shuffle of cards, not a secret
    for _ in range(20):
        rng.shuffle(out)
        if len(out) < 2 or out != list(items):
            break
    return out


def edge(word: str) -> str:
    """A word as written, without the punctuation around it (a hyphen or apostrophe inside it, or a minus before it,
    stays): the spelling a card shows and a sentence is changed to."""
    return word.strip(".,;:!?\"'()\u2018\u2019\u201c\u201d")


def word_in(phrase: str, text: str) -> bool:
    """Whether `phrase` is in `text` as whole words, ignoring case."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE) is not None


def swap_word(text: str, old: str, new: str, *, count: int = 1) -> str:
    """`text` with the first `count` whole-word `old` replaced by `new`, ignoring case (0 replaces every one)."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text, count=count, flags=re.IGNORECASE)


@dataclass(frozen=True)
class Cover:
    """How one fact or claim is tested: every way (`rounds`), those held out (`held_out`) and the `problem`, if any."""

    rounds: tuple[str, ...]
    held_out: tuple[str, ...]
    problem: str = ""


def cover(ways: Collection[str], held_out: Collection[str], *, new_form: str) -> Cover:
    """The coverage rule both stories and lessons share: a fact is tested by at least two round types, and at least
    one is held out. `new_form` finishes the held-out message ("in a form the text did not use")."""
    rounds = tuple(sorted(set(ways)))
    held = tuple(r for r in rounds if r in held_out)
    problem = ""
    if len(rounds) < 2:
        problem = "tested by fewer than two round types"
    elif not held:
        problem = f"no held-out round asks it {new_form}"
    return Cover(rounds, held, problem)
