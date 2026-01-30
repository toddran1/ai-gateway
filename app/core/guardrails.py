from app.schemas.chat import ChatRequest
from app.core.config import settings
from fastapi import HTTPException

def validate_chat_request(req: ChatRequest) -> None:
    if len(req.messages) == 0:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    if len(req.messages) > settings.max_messages:
        raise HTTPException(status_code=400, detail="too many messages")

    total = sum(len(m.content) for m in req.messages)
    if total > settings.max_total_chars:
        raise HTTPException(status_code=400, detail="request too large")

    # Tiny example safety rule (we’ll improve later)
    for m in req.messages:
        if "password" in m.content.lower():
            # Not “content moderation”, just a simple policy example
            raise HTTPException(status_code=400, detail="Do not include secrets in prompts")
