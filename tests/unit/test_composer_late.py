import pytest
from pydantic import ValidationError

from strata_python.equations import parse_statement
from strata_python.maths._equation_composer import ComposerParams


def _canonical(tokens: list[str]) -> str:
    statement = parse_statement(tokens)
    assert statement is not None
    assert not isinstance(statement, str)
    return statement.canonical()


def test_a_chain_with_not_equal_matches_its_mirror() -> None:
    assert _canonical(["1", "<", "2", "≠", "3"]) == _canonical(["3", "≠", "2", ">", "1"])


def test_a_balance_never_offers_a_total_the_parser_refuses() -> None:
    choose = {"values": [1, 2], "left": ["?", 1000], "relation": "<", "right": [1000, 1000]}
    # The only true statement needs the term 2000, so the sheet is refused when authored, not at marking.
    with pytest.raises(ValidationError, match="no statement"):
        ComposerParams.model_validate({"panels": [{"choose": choose}], "slots": [{}]})
