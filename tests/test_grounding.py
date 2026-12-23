import pytest

from contract_intel.grounding import covers_key_terms, key_terms


def test_key_terms_drop_question_words_and_fillers() -> None:
    assert key_terms("How much notice is needed to terminate the agreement?") == {
        "notice",
        "terminate",
        "agreement",
    }


@pytest.mark.parametrize(
    ("question", "evidence", "expected"),
    [
        (
            "How much notice is needed to terminate the agreement?",
            ["COMMISSION may terminate this Agreement by giving CONSULTANT thirty-day notice"],
            True,
        ),
        # the liability-cap mix-up: "maximum" and "cap" are not in the evidence
        (
            "What is the maximum liability cap?",
            ["Liability Insurance in the minimum amount of one million dollars"],
            False,
        ),
        # words spread over several quotes still count
        ("What is the notice and fee?", ["thirty days notice", "the fee is paid"], True),
        # one key term is too little to prove the passage is on topic
        ("What is the term?", ["the term of insurance"], False),
        ("", ["anything"], False),
    ],
)
def test_covers_key_terms(question: str, evidence: list[str], expected: bool) -> None:
    assert covers_key_terms(question, evidence) is expected
