from abc import ABC, abstractmethod
from typing import AsyncIterator
from app.schemas.chat import ChatRequest, ChatResponse

class LLMProvider(ABC):
    @abstractmethod
    async def chat(self, req: ChatRequest, request_id: str | None = None) -> ChatResponse:
        raise NotImplementedError

    @abstractmethod
    def chat_stream(self, req: ChatRequest, request_id: str | None = None) -> AsyncIterator[str]:
        raise NotImplementedError
