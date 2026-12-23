import json

import pytest
from pydantic import BaseModel

from contract_intel.llm.base import LLMError
from contract_intel.llm.structured import ask_structured
from tests.fakes import QueueLLM


class Thing(BaseModel):
    name: str
    count: int


def _ask(llm: QueueLLM, retries: int = 2) -> Thing | str:
    return ask_structured(
        llm,
        Thing,
        system="sys",
        build_user=lambda feedback: f"user|{feedback}",
        schema={"type": "object"},
        max_retries=retries,
        label="test",
    )


def test_valid_reply_is_returned_at_once() -> None:
    llm = QueueLLM(json.dumps({"name": "a", "count": 1}))
    assert _ask(llm) == Thing(name="a", count=1)
    assert llm.prompts == ["user|None"]


def test_bad_reply_is_retried_with_feedback_about_what_was_wrong() -> None:
    llm = QueueLLM("not json", json.dumps({"name": "a", "count": "many"}), '{"name":"b","count":2}')
    assert _ask(llm) == Thing(name="b", count=2)
    assert len(llm.prompts) == 3
    assert llm.prompts[0] == "user|None"
    assert "invalid JSON" in llm.prompts[1]
    assert "count" in llm.prompts[2]  # the second failure names the offending field


def test_gives_up_with_a_message_after_the_retries() -> None:
    llm = QueueLLM("nope")
    result = _ask(llm, retries=1)
    assert isinstance(result, str)
    assert "2 attempts" in result
    assert len(llm.prompts) == 2


def test_connection_errors_are_not_swallowed() -> None:
    with pytest.raises(LLMError):
        _ask(QueueLLM(LLMError("down")))
