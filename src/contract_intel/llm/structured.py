"""Ask a model for JSON and validate it, retrying with feedback when it is malformed."""

import logging
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from contract_intel.llm.base import LLMClient

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def ask_structured(
    llm: LLMClient,
    model: type[T],
    *,
    system: str,
    build_user: Callable[[str | None], str],
    schema: dict[str, Any],
    max_retries: int,
    label: str,
) -> T | str:
    """Return a validated ``model`` instance, or an error message once the retries run out.

    ``build_user`` receives feedback about the previous bad reply (None on the first try) so the
    prompt can tell the model what was wrong. Connection problems raise ``LLMError`` and are
    not retried here.
    """
    feedback: str | None = None
    for _ in range(max_retries + 1):
        raw = llm.generate_json(system=system, user=build_user(feedback), schema=schema)
        try:
            return model.model_validate_json(raw)
        except ValidationError as exc:
            feedback = "invalid JSON for the required schema: " + "; ".join(
                f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:3]
            )
            logger.warning("%s: %s", label, feedback)
    return f"model did not return valid JSON after {max_retries + 1} attempts ({feedback})"
