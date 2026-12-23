from fastapi.testclient import TestClient

from contract_intel.main import create_app


def test_health_ok() -> None:
    client = TestClient(create_app())
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["version"]


def test_request_id_is_generated_and_echoed() -> None:
    client = TestClient(create_app())
    assert client.get("/health").headers["x-request-id"]
    res = client.get("/health", headers={"x-request-id": "abc123"})
    assert res.headers["x-request-id"] == "abc123"


def test_json_responses_declare_utf8(client: TestClient) -> None:
    response = client.get("/health")
    assert response.headers["content-type"] == "application/json; charset=utf-8"
