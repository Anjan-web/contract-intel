from fastapi.testclient import TestClient

from contract_intel.main import create_app


def test_health_ok() -> None:
    res = TestClient(create_app()).get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_request_id_is_generated_and_echoed() -> None:
    client = TestClient(create_app())
    assert client.get("/health").headers["x-request-id"]
    res = client.get("/health", headers={"x-request-id": "abc123"})
    assert res.headers["x-request-id"] == "abc123"
