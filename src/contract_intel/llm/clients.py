"""LLM clients: local Ollama for development, any OpenAI-compatible server for deployment."""

import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from contract_intel.llm.base import LLMError
from contract_intel.metrics import record_llm_call

logger = logging.getLogger(__name__)


MAX_WAIT_S = 60.0  # never sleep longer than this for one retry


def _wait_time(response: httpx.Response, attempt: int) -> float:
    """How long to wait before retrying a refused request: what the server asks for, else 2, 4,
    8... seconds."""
    try:
        asked = float(response.headers.get("retry-after", ""))
    except ValueError:
        asked = 0.0
    return min(MAX_WAIT_S, asked if asked > 0 else 2.0 ** (attempt + 1))


def _post(
    client: httpx.Client,
    url: str,
    payload: dict[str, Any],
    what: str,
    *,
    retries: int = 0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """POST once, retrying when the server is busy. ``retries`` is how many times to wait and
    try again after HTTP 429 (rate limit) or 503; hosted models with a free plan need this."""
    attempt = 0
    while True:
        try:
            try:
                response = client.post(url, json=payload)
            except httpx.TimeoutException:
                # A busy or still-loading model often answers on the second try.
                response = client.post(url, json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"could not reach {what} at {url}: {type(exc).__name__}: {exc}") from exc
        if response.status_code in (429, 503) and attempt < retries:
            wait = _wait_time(response, attempt)
            logger.warning("%s is busy (HTTP %s); waiting %.0fs", what, response.status_code, wait)
            sleep(wait)
            attempt += 1
            continue
        break
    if response.status_code != 200:
        raise LLMError(f"{what} returned HTTP {response.status_code}: {response.text[:300]}")
    try:
        body = response.json()
    except ValueError as exc:
        raise LLMError(f"{what} returned a non-JSON response") from exc
    if not isinstance(body, dict):
        raise LLMError(f"{what} returned an unexpected response")
    return body


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


class OllamaClient:
    """Talks to Ollama's native chat API, which can constrain output to a JSON schema."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        num_ctx: int = 6144,
    ) -> None:
        self._model = model
        self._num_ctx = num_ctx
        self._url = base_url.rstrip("/") + "/api/chat"
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def generate_json(self, *, system: str, user: str, schema: dict[str, Any]) -> str:
        payload = {
            "model": self._model,
            "stream": False,
            "format": schema,  # grammar-constrained decoding: the reply must fit the schema
            # temperature 0 makes extraction repeatable; num_ctx stops long prompts being cut off
            "options": {"temperature": 0, "num_ctx": self._num_ctx},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        started = time.perf_counter()
        try:
            body = _post(self._client, self._url, payload, "Ollama")
        except LLMError as exc:
            record_llm_call(self._model, seconds=time.perf_counter() - started, ok=False)
            if "HTTP 404" in str(exc):
                raise LLMError(
                    f"Ollama does not have the model '{self._model}'. "
                    f"Download it with: ollama pull {self._model}"
                ) from exc
            raise
        record_llm_call(
            self._model,
            seconds=time.perf_counter() - started,
            prompt_tokens=_count(body.get("prompt_eval_count")),
            completion_tokens=_count(body.get("eval_count")),
        )
        message = body.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise LLMError("Ollama reply had no message content")
        return content


class OpenAICompatibleClient:
    """Any server that speaks the OpenAI chat API (vLLM, Groq, OpenRouter, Together...)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 300.0,
        transport: httpx.BaseTransport | None = None,
        max_rate_limit_retries: int = 0,
        extra_body: dict[str, Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = model
        self._retries = max_rate_limit_retries
        self._extra_body = extra_body or {}
        self._sleep = sleep
        self._url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout_s, transport=transport, headers=headers)

    def generate_json(self, *, system: str, user: str, schema: dict[str, Any]) -> str:
        # json_object mode is the widest-supported option, so describe the shape in the prompt.
        shape = json.dumps(schema)
        payload = {
            "model": self._model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": f"{system}\n\nReply with JSON matching: {shape}"},
                {"role": "user", "content": user},
            ],
            **self._extra_body,
        }
        started = time.perf_counter()
        try:
            body = _post(
                self._client,
                self._url,
                payload,
                "the LLM server",
                retries=self._retries,
                sleep=self._sleep,
            )
        except LLMError:
            record_llm_call(self._model, seconds=time.perf_counter() - started, ok=False)
            raise
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        record_llm_call(
            self._model,
            seconds=time.perf_counter() - started,
            prompt_tokens=_count(usage.get("prompt_tokens")),
            completion_tokens=_count(usage.get("completion_tokens")),
        )
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM server reply had no message content") from exc
        if not isinstance(content, str):
            raise LLMError("LLM server reply had no message content")
        return content
