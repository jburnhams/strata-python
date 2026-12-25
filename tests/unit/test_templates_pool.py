"""`params.one_of`: a pool of authored questions for a step, over every maths generator."""

from __future__ import annotations

import json
import random
from typing import Any, cast

import pytest
from pydantic import ValidationError

from strata_python import pen_canvas
from strata_python.maths import all_generators
from strata_python.templates import (
    BuiltRound,
    Generator,
    GeneratorRegistry,
    PooledParams,
    RoundTemplate,
    Step,
    VerificationContext,
    Wording,
    pool_entries,
    verify_template,
)

CTX = VerificationContext()
STEP = Step(label="one", scaffolding="independent")
GENERATORS = {g.ref.rsplit(".", 1)[1]: g for g in all_generators()}


def build(gen: Generator, params: dict[str, Any], seed: int) -> BuiltRound:
    model = gen.ParamsModel.model_validate(params)
    return gen.generate(CTX, model, gen.DataModel.model_validate({}), Wording(), STEP, random.Random(seed))  # noqa: S311


def _questions(name: str, field: str, key: str, base: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Three authored questions, taken from rounds the generator makes up itself."""
    found: dict[str, Any] = {}
    for seed in range(200):
        question = build(GENERATORS[name], base or {}, seed).key[key]
        found.setdefault(json.dumps(question, sort_keys=True), question)
        if len(found) == 3:
            return [{field: q} for q in found.values()]
    raise AssertionError(f"{name} made fewer than 3 questions")


def _canvases() -> list[dict[str, Any]]:
    found: dict[str, Any] = {}
    for seed in range(50):
        canvas = pen_canvas.generate(random.Random(seed), "colour").model_dump(mode="json", by_alias=True)  # noqa: S311
        found.setdefault(json.dumps(canvas, sort_keys=True), canvas)
    return [{"authored": c} for c in list(found.values())[:3]]


def _rubrics() -> list[dict[str, Any]]:
    return [
        {
            "rubric": {
                "mode": "exact",
                "input": "text",
                "prompt": f"Write the number after {n}.",
                "forms": [str(n + 1)],
            }
        }
        for n in (1, 2, 3)
    ]


def _template(gen: Generator, pool: list[dict[str, Any]], **shared: Any) -> RoundTemplate:
    return RoundTemplate.model_validate(
        {
            "id": "pooled",
            "role": "practice",
            "title": "Pooled",
            "description": "A pool of authored questions.",
            "icon": {"picture": "star"},
            "area": "maths",
            "curriculum": {},
            "mechanics": {"stimulus": {}, "interaction": "encode_compose", "scoring": "verifier_check"},
            "inputs": {},
            "generator": {"ref": gen.ref, "version": gen.version, "params": {**shared, "one_of": pool}},
            "wording": {},
            "steps": [{"label": "one", "scaffolding": "independent"}],
        }
    )


def _registry() -> GeneratorRegistry:
    registry = GeneratorRegistry()
    for gen in all_generators():
        registry.register(gen)
    return registry


def test_every_maths_generator_takes_a_pool() -> None:
    for gen in all_generators():
        assert issubclass(gen.ParamsModel, PooledParams), gen.ref
        assert "one_of" in gen.ParamsModel.model_json_schema()["properties"], gen.ref


POOLS = {
    "value_entry": lambda: _questions("value_entry", "spec", "question"),
    "diagram_entry": lambda: _questions("diagram_entry", "spec", "question"),
    "grid_work": lambda: _questions("grid_work", "spec", "question", {"task": "path"}),
    "ruler": lambda: _questions("ruler", "spec", "question", {"task": "draw"}),
    "equation_item": lambda: _questions("equation_from_picture", "item", "item"),
    "pen_canvas": _canvases,
    "rubric_marker": _rubrics,
}


@pytest.mark.parametrize("name", sorted(POOLS))
def test_pool_draws_marks_and_verifies(name: str) -> None:
    gen = GENERATORS.get(name) or GENERATORS["equation_from_picture"]
    pool = POOLS[name]()
    params = {"one_of": pool}
    assert len(pool_entries(gen.ParamsModel.model_validate(params))) == 3

    seen: set[str] = set()
    for seed in range(30):
        built = build(gen, params, seed)
        assert built == build(gen, params, seed)
        assert "one_of" not in json.dumps(built.key)
        seen.add(json.dumps(built.key, sort_keys=True))
        sample = cast("Any", gen).sample_responses(built, built.key)
        for response in sample.valid:
            assert gen.check(built.key, response).correct
    assert len(seen) == 3

    report = verify_template(_template(gen, pool), _registry(), CTX)
    assert report.ok, report.issues
    assert report.steps[0].distinct_answers == 3


def test_questions_sharing_an_answer_still_count_as_variety() -> None:
    pool = _rubrics()
    for n, entry in enumerate(pool):
        entry["rubric"] = {**entry["rubric"], "forms": ["7"], "prompt": f"Question {n}: write seven."}
    report = verify_template(_template(GENERATORS["rubric_marker"], pool), _registry(), CTX)
    assert report.ok, report.issues


def test_a_pool_draws_the_same_way_under_shared_and_flat_params() -> None:
    gen = GENERATORS["grid_work"]
    pool = _questions("grid_work", "spec", "question", {"task": "path"})
    shared = gen.ParamsModel.model_validate({"task": "path", "one_of": pool})
    assert len(pool_entries(shared)) == 3
    flat = GENERATORS["number_pyramid"].ParamsModel
    entries = [{"height": 3}, {"height": 4}]
    assert len(pool_entries(flat.model_validate({"one_of": entries}))) == 2


def test_no_pool_leaves_a_seed_as_it_was() -> None:
    gen = GENERATORS["number_pyramid"]
    assert pool_entries(gen.ParamsModel.model_validate({"one_of": None})) == ()
    assert build(gen, {}, 7) == build(gen, {"one_of": None}, 7)


@pytest.mark.parametrize(
    ("pool", "message"),
    [
        ("x", "at least 2 entries"),
        ([{}], "at least 2 entries"),
        ([{}, 3], r"one_of\[1\] must be an object"),
        ([{}, {"one_of": []}], r"one_of\[1\] must be an object"),
        ([{}, {}], "all be different"),
        ([{}, {"height": 99}], r"one_of\[1\] is not valid: height"),
    ],
)
def test_a_bad_pool_is_refused(pool: object, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GENERATORS["number_pyramid"].ParamsModel.model_validate({"one_of": pool})


def test_every_entry_is_proved_even_if_no_seed_draws_it(monkeypatch: pytest.MonkeyPatch) -> None:
    gen = GENERATORS["rubric_marker"]
    pool = _rubrics()
    real = gen.check

    def check(key: Any, response: Any) -> Any:
        verdict = real(key, response)
        # The third question alone is broken.
        return real(key, {}) if key["params"]["forms"] == ["4"] else verdict

    monkeypatch.setattr(gen, "check", check)
    report = verify_template(_template(gen, pool), _registry(), CTX, seeds=1)
    assert "/steps/0/params/one_of/2" in {i.path for i in report.issues}, report.issues
