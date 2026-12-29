import pytest

from flagos_compressor_runtime.cli import grade_answer


@pytest.mark.parametrize("text", [" A", "Answer: A", "(A)", "A. Explanation", "a\n"])
def test_mmlu_accepts_a_leading_choice(text):
    assert grade_answer({"expected": "A", "answer_type": "multiple_choice"}, text)


@pytest.mark.parametrize("text", ["", "An answer", "I think A", "B", "Answer: D"])
def test_mmlu_does_not_find_an_answer_anywhere_in_response(text):
    assert not grade_answer({"expected": "A", "answer_type": "multiple_choice"}, text)


def test_exact_match_and_ungraded_requests_keep_their_semantics():
    assert grade_answer({"expected": "Paris"}, " Paris\n")
    assert not grade_answer({"expected": "Paris"}, "Paris is the answer.")
    assert grade_answer({}, "A") is None
