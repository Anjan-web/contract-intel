"""What the model returns when answering a question.

The schema is written out by hand, with no nested definitions or references, because the
constrained decoding in local servers handles plain flat schemas most reliably.
"""

from typing import Any

from pydantic import BaseModel, Field


class QAAnswer(BaseModel):
    answerable: bool = Field(description="true only if the excerpts contain the answer")
    answer: str = Field(default="", description="the answer in at most three sentences")
    quotes: list[str] = Field(
        default_factory=list, description="exact words from the excerpts that support the answer"
    )


def answer_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "answerable": {"type": "boolean"},
            "answer": {"type": "string"},
            "quotes": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["answerable", "answer", "quotes"],
    }


class Verdict(BaseModel):
    directly_answers: bool = Field(
        description="true only if the quoted passages directly answer the question as asked"
    )
    reason: str = Field(default="", description="one short sentence explaining the verdict")


def verdict_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "directly_answers": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["directly_answers", "reason"],
    }
