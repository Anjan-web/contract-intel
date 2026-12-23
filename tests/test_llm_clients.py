import json

import httpx
import pytest

from contract_intel.llm.base import LLMError
from contract_intel.llm.clients import OllamaClient, OpenAICompatibleClient

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}}


def _client(handler: httpx.MockTransport) -> OllamaClient:
    return OllamaClient("http://ollama.test/", "qwen-test", transport=handler)


def test_ollama_sends_schema_and_returns_content() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": '{"a": 1}'}})

    reply = _client(httpx.MockTransport(handler)).generate_json(
        system="sys", user="usr", schema=SCHEMA
    )
    assert reply == '{"a": 1}'
    assert seen["url"] == "http://ollama.test/api/chat"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == "qwen-test"
    assert body["format"] == SCHEMA
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0, "num_ctx": 6144}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_ollama_missing_model_explains_how_to_pull() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(404, json={"error": "not found"}))
    with pytest.raises(LLMError, match="ollama pull qwen-test"):
        _client(transport).generate_json(system="s", user="u", schema=SCHEMA)


def test_ollama_server_error_and_unreachable_become_llm_errors() -> None:
    boom = httpx.MockTransport(lambda r: httpx.Response(500, text="kaput"))
    with pytest.raises(LLMError, match="HTTP 500"):
        _client(boom).generate_json(system="s", user="u", schema=SCHEMA)

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(LLMError, match="could not reach"):
        _client(httpx.MockTransport(refuse)).generate_json(system="s", user="u", schema=SCHEMA)


def test_ollama_reply_without_content_is_an_error() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(LLMError, match="no message content"):
        _client(transport).generate_json(system="s", user="u", schema=SCHEMA)


def test_openai_compatible_sends_key_and_json_mode() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    client = OpenAICompatibleClient(
        "https://llm.test/v1", "m", api_key="secret", transport=httpx.MockTransport(handler)
    )
    assert client.generate_json(system="sys", user="usr", schema=SCHEMA) == '{"ok": true}'
    assert seen["auth"] == "Bearer secret"
    assert seen["url"] == "https://llm.test/v1/chat/completions"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["response_format"] == {"type": "json_object"}
    assert "answer" in body["messages"][0]["content"]  # the schema is described in the prompt


def test_openai_compatible_bad_reply_is_an_error() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []}))
    client = OpenAICompatibleClient("https://llm.test/v1", "m", transport=transport)
    with pytest.raises(LLMError, match="no message content"):
        client.generate_json(system="s", user="u", schema=SCHEMA)
