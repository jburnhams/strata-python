from strata_python.maths._equation_composer import ComposerParams, check_composer


def test_a_comparison_of_two_piles_does_not_take_their_total() -> None:
    params = ComposerParams.model_validate(
        {
            "scene": [{"id": "a", "kind": "fish", "count": 8}, {"id": "b", "kind": "leaf", "count": 6}],
            "slots": [{"template": ["_", ">", "_"]}],
            "relations": ["<", ">"],
            "operands_max": 1,
        }
    )
    assert check_composer(params, {"sentences": [["8", ">", "6"]]}).correct
    assert not check_composer(params, {"sentences": [["14", ">", "6"]]}).correct
