from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_chat_empty_messages():
    r = client.post("/v1/chat", json={"messages": []})
    assert r.status_code == 400

def test_chat_blocks_secrets():
    r = client.post("/v1/chat", json={
        "messages": [{"role": "user", "content": "my password is 123"}]
    })
    assert r.status_code == 400
