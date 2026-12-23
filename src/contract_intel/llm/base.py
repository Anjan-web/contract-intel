"""The one interface the rest of the app uses to talk to a language model."""

from typing import Any, Protocol


class LLMError(Exception):
    """The model could not be reached or refused the request (not a bad answer)."""


class LLMClient(Protocol):
    def generate_json(self, *, system: str, user: str, schema: dict[str, Any]) -> str:
        """Return the model's reply as a JSON string that should follow ``schema``.

        Implementations ask the server to constrain the output where it can, but the
        caller must still validate: no model is guaranteed to obey the schema.
        """
        ...
