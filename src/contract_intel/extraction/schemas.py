"""What we ask the model to return for each field.

The schema is deliberately flat: no nulls or unions, because the constrained decoding in
local servers handles plain types most reliably. Empty values mean "nothing here".
"""

from typing import Any

from pydantic import BaseModel, Field


class FieldAnswer(BaseModel):
    # Order matters (see the Q&A schema): the verdict comes after the evidence.
    value: str = Field(default="", description="the extracted value, or empty if not found")
    quote: str = Field(
        default="", description="exact words copied from the excerpts that support the value"
    )
    page: int = Field(default=0, description="the page number of the excerpt, 0 if not found")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    found: bool = Field(description="true only if the excerpts state the answer")


def answer_schema() -> dict[str, Any]:
    schema = FieldAnswer.model_json_schema()
    # Every key is required so the model must write the evidence before the verdict.
    schema["required"] = list(schema["properties"])
    return schema
