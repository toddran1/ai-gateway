from fastapi.testclient import TestClient
from app.main import app

def test_health_has_request_id_header():
    client = TestClient(app)
    r = client.get("/health", headers={"x-request-id": "test-123"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "test-123"
