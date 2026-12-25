"""`params.one_of`: a list of authored questions for one step, drawn from by the round's seeded rng.

A params model opts in by subclassing `PooledParams`, and its generator by starting `generate` with
`params = drawn(params, rng)`. Each entry is a set of params laid over the step's other params, so the same mechanism
serves a single nested question (`spec`, `item`, `authored`, `rubric`), flat params and params that go together. The
key is built from the drawn entry alone, so marking, feedback and replay never see the pool."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any, Self, cast

from pydantic import BaseModel, Field, ModelWrapValidatorHandler, PrivateAttr, ValidationError, model_validator

__all__ = ["PooledParams", "drawn", "pool_entries"]

POOL_KEY = "one_of"


class PooledParams(BaseModel):
    """Base of a generator's `ParamsModel` that may hold a pool of authored questions."""

    # Excluded from dumps: a key made from the params stays readable by releases without pools.
    one_of: tuple[dict[str, Any], ...] | None = Field(
        default=None,
        exclude=True,
        description=(
            "A pool of at least 2 different authored questions; each round's seed draws one. Each entry is an object of "
            "params laid over this step's other params."
        ),
    )
    _entries: tuple[BaseModel, ...] = PrivateAttr(default=())

    @model_validator(mode="wrap")
    @classmethod
    def _read_pool(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        if not isinstance(data, Mapping):
            return handler(data)
        given = dict(cast("Mapping[str, Any]", data))
        raw: object = given.pop(POOL_KEY, None)
        if raw is None:
            return handler(cast("Any", data))
        if not isinstance(raw, Sequence) or isinstance(raw, str) or len(cast("Sequence[object]", raw)) < 2:
            raise ValueError(f"{POOL_KEY} must be a list of at least 2 entries.")
        merged: list[dict[str, Any]] = []
        entries: list[Self] = []
        for index, entry in enumerate(cast("Sequence[object]", raw)):
            if not isinstance(entry, Mapping) or POOL_KEY in entry:
                raise ValueError(f"{POOL_KEY}[{index}] must be an object of params without its own {POOL_KEY}.")
            merged.append({**given, **cast("Mapping[str, Any]", entry)})
            try:
                entries.append(cls.model_validate(merged[-1]))
            except ValidationError as error:
                found = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'params'}: {e['msg']}" for e in error.errors()[:5])
                raise ValueError(f"{POOL_KEY}[{index}] is not valid: {found}") from error
        if len({e.model_dump_json() for e in entries}) != len(entries):
            raise ValueError(f"{POOL_KEY} entries must all be different.")
        # The pool's own model carries the first entry's params, which satisfies any required field.
        whole = handler(cast("Any", {**merged[0], POOL_KEY: raw}))
        whole._entries = tuple(entries)
        return whole


def pool_entries(params: BaseModel) -> tuple[BaseModel, ...]:
    """The validated params of each pool entry, or `()` when the params hold no pool."""
    return params._entries if isinstance(params, PooledParams) else ()  # pyright: ignore[reportPrivateUsage]


def drawn[P: BaseModel](params: P, rng: random.Random) -> P:
    """The params this round plays. Takes nothing from `rng` without a pool, so earlier seeds build the same rounds."""
    entries = pool_entries(params)
    return cast("P", rng.choice(entries)) if entries else params
