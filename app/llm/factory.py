from app.core.config import settings
from app.llm.openai_provider import OpenAIProvider
from app.llm.ollama_provider import OllamaProvider
from app.llm.base import LLMProvider

def get_provider() -> LLMProvider:
    if settings.llm_provider.lower() == "openai":
        return OpenAIProvider()
    return OllamaProvider()
