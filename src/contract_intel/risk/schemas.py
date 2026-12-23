"""What the model returns for a presence rule (flat, for constrained decoding)."""

from typing import Any

from pydantic import BaseModel, Field


class RiskAnswer(BaseModel):
    risky: bool = Field(description="true only if the excerpts contain this risk")
    explanation: str = Field(default="", description="at most two sentences, plain language")
    quote: str = Field(default="", description="exact words from the excerpts showing the risk")


def risk_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "risky": {"type": "boolean"},
            "explanation": {"type": "string"},
            "quote": {"type": "string"},
        },
        "required": ["risky", "explanation", "quote"],
    }
