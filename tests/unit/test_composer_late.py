from strata_python.equations import parse_statement
from strata_python.maths._equation_composer import ComposerParams, _pool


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
