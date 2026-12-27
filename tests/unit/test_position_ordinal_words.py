"""A relative question says "just" when only the nearest one is the answer."""

import random

from strata_python.maths import position_ordinal as po


def test_a_nearest_only_left_or_right_question_says_just() -> None:
    for seed in range(20):
        q = po.generate_position_ordinal(random.Random(seed), "relative")  # noqa: S311 - a seeded question
        prompt = po._prompt(q)  # pyright: ignore[reportPrivateUsage]
        assert f"just to the {q.ask.direction} of" in prompt


def test_beside_asks_for_everyone_and_the_frame_is_said() -> None:
    seen: set[str] = set()
    for seed in range(60):
        rng = random.Random(seed)  # noqa: S311
        for op in ("beside", "relative"):
            q = po.generate_position_ordinal(rng, op)
            text = po._question_text(q)  # pyright: ignore[reportPrivateUsage]
            if op == "beside" and q.ask.answer != "count":
                assert text.startswith("Tick everyone beside ")
                seen.add(op)
            elif op == "relative" and q.frame != "subject" and q.layout != "seats" and "left" in text:
                assert "in the picture" in text
                seen.add(op)
    assert seen == {"beside", "relative"}
