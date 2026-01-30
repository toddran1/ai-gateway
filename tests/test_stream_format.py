from fastapi.testclient import TestClient
from app.main import app

def test_stream_returns_sse():
    client = TestClient(app)
    r = client.post("/v1/chat/stream", json={
        "messages": [{"role": "user", "content": "hello"}]
    })
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
