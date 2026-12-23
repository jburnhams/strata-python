import random

from strata_python import pen_canvas
from strata_python.equations import parse_statement
from strata_python.maths._equation_composer import ComposerParams, Panel, _picture, _pool


def _canonical(tokens: list[str]) -> str:
    statement = parse_statement(tokens)
    assert statement is not None
    assert not isinstance(statement, str)
    return statement.canonical()


def test_a_chain_with_not_equal_matches_its_mirror() -> None:
    assert _canonical(["1", "<", "2", "≠", "3"]) == _canonical(["3", "≠", "2", ">", "1"])


def test_a_chain_of_equals_and_not_equal_matches_its_mirror() -> None:
    assert _canonical(["1", "=", "2", "≠", "3"]) == _canonical(["3", "≠", "2", "=", "1"])


def test_a_balance_never_offers_a_total_the_parser_refuses() -> None:
    choose = {"values": [1, 2], "left": ["?", 1000], "relation": "<", "right": [1000, 1000]}
    params = ComposerParams.model_validate({"panels": [{"choose": choose}], "slots": [{}], "relations": ["<"]})
    tiles = [tokens for _, _, _, tokens in _pool(params)]
    assert tiles
    assert all("2000" not in tokens for tokens in tiles)


def test_a_given_symbol_uses_up_its_number_from_the_bank() -> None:
    nodes = [{"id": "g", "symbol": "a", "given": 1}, {"id": "e", "symbol": "a"}] + [{"id": f"n{i}"} for i in range(10)]
    task = {"id": "l", "nodes": nodes, "lines": [[n["id"] for n in nodes]], "total": 67, "values": list(range(1, 12))}
    numbers = pen_canvas._numbering(pen_canvas.LinesumTask.model_validate(task))
    assert numbers["e"] == 1
    assert sorted(numbers.values()) == list(range(1, 12))
    unbanked = task | {"values": list(range(2, 13))}
    assert pen_canvas._numbering(pen_canvas.LinesumTask.model_validate(unbanked)) == {}


def test_a_long_row_stays_inside_the_picture() -> None:
    items = [{"kind": "apple", "row": 0}] * 12 + [{"kind": "apple", "row": 1}]
    picture = _picture(Panel.model_validate({"items": items, "group_by": ["row"]}), random.Random(1))  # noqa: S311
    assert picture is not None
    width = picture["viewBox"][0]
    assert all(node["at"][0] + node["size"] / 2 <= width for node in picture["nodes"])
