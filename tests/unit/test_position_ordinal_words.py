"""A relative question says "just" when only the nearest one is the answer."""

import random

from strata_python.maths import position_ordinal as po


def test_a_nearest_only_left_or_right_question_says_just() -> None:
    for seed in range(20):
        q = po.generate_position_ordinal(random.Random(seed), "relative")  # noqa: S311 - a seeded question
        prompt = po._prompt(q)  # pyright: ignore[reportPrivateUsage]
        assert f"just to the {q.ask.direction} of" in prompt
