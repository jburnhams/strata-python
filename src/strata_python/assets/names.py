"""How the asset libraries write names, tags and variants, so one word means the same in each.

    clean_name("  Fire  Engine ")                 "fire engine"
    parse_tags(["Sliced", "side view"])           "side-view sliced"
    parse_variants("cut: whole sliced")           {"cut": ["whole", "sliced"]}

Moved here from strata-etch when strata-threedee needed the same rules: a synonym is another name of one concept, and a
way its assets differ (sliced, seen from the side) is a tag on the asset, never a concept of its own."""

from __future__ import annotations

import re
from collections.abc import Iterable

TAG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
TAG_LIMIT, TAGS_LIMIT = 30, 12


def clean_name(text: str) -> str:
    """A name as it is stored and looked up: lower case, single spaces."""
    return " ".join((text or "").split()).lower()


def parse_tags(tags: Iterable[str]) -> str:
    """An asset's tags as they are stored: lower case, sorted, no repeats, spaces between. ValueError for a bad one."""
    clean = sorted({"-".join(t.lower().split()) for t in tags if t.strip()})
    for t in clean:
        if len(t) > TAG_LIMIT or not TAG.fullmatch(t):
            raise ValueError(f"A tag is letters, digits and hyphens, at most {TAG_LIMIT} characters; not {t!r}.")
    if len(clean) > TAGS_LIMIT:
        raise ValueError(f"Use at most {TAGS_LIMIT} tags; this is {len(clean)}.")
    return " ".join(clean)


def parse_variants(text: str) -> dict[str, list[str]]:
    """A concept's variants by facet, from `cut: whole sliced; view: side-view front-view`. The first value of a facet is
    the one a plain request means. ValueError for anything else."""
    out: dict[str, list[str]] = {}
    for part in filter(None, (p.strip() for p in text.split(";"))):
        facet, _, listed = part.partition(":")
        values = listed.split()
        if not TAG.fullmatch(facet) or len(values) < 2 or len(set(values)) < len(values) or facet in out:
            raise ValueError(f"Variants are a facet and two or more values, as in 'cut: whole sliced'; not {part!r}.")
        parse_tags(values)
        out[facet] = values
    return out
