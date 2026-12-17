"""tags: the shared shape of curated tags, so every app that lets a person tag items (a video, a photo, a page) names, folds and
colours them the same way and the shared React components (`TagLozenge`, `TagGrid`) read one contract.

A tag has a *type* (a short curated list that only a person changes: theme, occasion, franchise...) and a *value* (free-form text
inside a type, folded to a *key* so "Dinosaurs", "dinosaur" and "The Dinosaurs" are one tag). The first spelling seen is the
display name; an alias list the person keeps joins what folding cannot (`xmas` to `christmas`). A type has a colour *slot*
(0 to `COLOURS` - 1), never a colour: the app's theme gives each slot its look, in light and dark, so a tag is the same colour
wherever it is drawn.

    key = fold("The Dinosaurs!")                   # "dinosaur"
    Aliases({"occasion": {"xmas": "christmas"}}).resolve("occasion", "Xmas")   # TagRef("occasion", "christmas", "christmas")
    parse_ref("occasion:christmas")                # ("occasion", "christmas")

Storage is the app's own (an app has its own tables and its own idea of what an item is); this module is the pure parts and the
answer models. Pure Python, no I/O."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, Field

COLOURS = 8  # colour slots a type can take; the theme names them `tag-0` ... `tag-7`
SLUG = re.compile(r"^[a-z][a-z0-9-]{0,31}$")
KEY = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
ARTICLES = frozenset({"the", "a", "an"})
NOT_PLURAL = frozenset(
    {"news", "lens", "series", "species", "chaos", "pancreas", "bias", "gas", "kudos", "pathos", "ethos", "cosmos"}
)  # end in s, are one thing


class BadTag(ValueError):
    """A type or value that cannot be a tag; the message says why, in a sentence a person can act on."""


def _singular(word: str) -> str:
    """A word's plural folded to one form, conservatively: only the regular endings, and never a short word, an ss/us/is/as ending
    (`glass`, `bus`, `analysis`, `christmas` stay) or one of the few words that are not plurals (`news`, `lens`, `series`), so a fold never joins two words that are not the same."""
    if len(word) <= 3 or not word.endswith("s") or word.endswith(("ss", "us", "is", "as")) or word in NOT_PLURAL:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "zes", "sses")):
        return word[:-2]
    return word[:-1]


def fold(text: str) -> str:
    """The key a tag value folds to: accents, case and punctuation gone, `&` read as `and`, a leading article dropped, the last word
    made singular, words joined by `-`. Raises BadTag when nothing is left (so the person is told, not given an empty tag)."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().replace("&", " and ")
    plain = plain.replace("'", "").replace("\N{RIGHT SINGLE QUOTATION MARK}", "")
    words = re.findall(r"[a-z0-9]+", plain)
    if len(words) > 1 and words[0] in ARTICLES:
        words = words[1:]
    if not words:
        raise BadTag(f"“{text.strip()}” has no letters or digits to make a tag of.")
    words[-1] = _singular(words[-1])
    return "-".join(words)


def display(text: str) -> str:
    """A value as it is shown: its spaces tidied, its case kept as written."""
    return " ".join(text.split())


def type_slug(name: str) -> str:
    """The slug of a type's name (`Franchise or universe` -> `franchise-or-universe`), checked: a slug is in URLs and the database."""
    slug = "-".join(
        re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower())
    )
    if len(slug) > 32:
        raise BadTag(f"“{name.strip()}” is too long for a tag type: its slug may be 32 characters at most.")
    if not SLUG.match(slug):
        raise BadTag(f"“{name.strip()}” cannot be a tag type: it must start with a letter.")
    return slug


def parse_ref(text: str) -> tuple[str, str]:
    """`type:key` as the pair; BadTag when it is not both (a URL or a filter holds a tag as this)."""
    kind, _, key = text.partition(":")
    if not SLUG.match(kind) or not KEY.match(key):
        raise BadTag(f"“{text}” is not a tag: it should read type:value, such as occasion:christmas.")
    return kind, key


def colour_slot(slot: int | None, rank: int = 0) -> int:
    """A type's colour slot kept in range (a missing one is spread by the type's rank, so new types differ from each other)."""
    return (slot if slot is not None else rank) % COLOURS


@dataclass(frozen=True)
class TagRef:
    """One tag: its type, its folded key and the name to show."""

    type: str
    key: str
    name: str

    def __str__(self) -> str:
        return f"{self.type}:{self.key}"


class Aliases:
    """The person's alias list: `{type: {alias text: the value it means}}`. Both sides are folded, so `Xmas`, `xmas!` and `X-mas`
    are one alias. A chain (`a` means `b`, `b` means `c`) is followed to its end, and a loop is refused when the list is made."""

    def __init__(self, table: Mapping[str, Mapping[str, str]] | None = None) -> None:
        self._table: dict[str, dict[str, str]] = {}
        for kind, pairs in (table or {}).items():
            self._table[kind] = {fold(a): fold(b) for a, b in pairs.items()}
        for kind, pairs in self._table.items():
            for start in pairs:
                seen = {start}
                at = pairs[start]
                while at in pairs:
                    if at in seen:
                        raise BadTag(f"The aliases for {kind} loop back to “{at}”.")
                    seen.add(at)
                    at = pairs[at]

    def key(self, kind: str, text: str) -> str:
        """The key `text` means within a type: folded, then its aliases followed."""
        key = fold(text)
        pairs = self._table.get(kind, {})
        while key in pairs:
            key = pairs[key]
        return key

    def resolve(self, kind: str, text: str) -> TagRef:
        """`text` as a tag of this type: the key it means, and the text as the name unless an alias moved it (then the key's own words)."""
        key = self.key(kind, text)
        return TagRef(kind, key, display(text) if key == fold(text) else key.replace("-", " "))


class TagTypeOut(BaseModel):
    """`GET /tag-types` rows: a type, its colour slot and how many values it has."""

    type: str = Field(description="The type's slug, in URLs: `occasion`.")
    name: str = Field(description="What it is called: `Occasion`.")
    colour: int = Field(ge=0, lt=COLOURS, description="Its colour slot; the theme gives the slot a look.")
    values: int = Field(description="How many values the type has.")


class TagOut(BaseModel):
    """A tag on an item, as a lozenge needs it."""

    type: str
    key: str
    name: str
    colour: int = Field(ge=0, lt=COLOURS)


class TagValueOut(TagOut):
    """One value of a type, as the type's page lists it: how many items have it and an item's picture that stands for it."""

    items: int
    thumbnail: str | None = Field(default=None, description="A picture of one of its items, picked anew on each read.")
    thumbnail_item: str | None = Field(default=None, description="The item whose picture that is.")
