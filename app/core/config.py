from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Provider selection
    llm_provider: str = "ollama"  # "ollama" or "openai"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"

    # Guardrails
    max_messages: int = 30
    max_total_chars: int = 20000

    # Provider reliability settings
    llm_timeout_seconds: float = 30.0
    llm_connect_timeout_seconds: float = 5.0
    llm_retries: int = 2                 # total retries (not counting the first attempt)
    llm_retry_backoff_base: float = 0.4  # seconds
    llm_retry_backoff_max: float = 3.0   # seconds
    
    # RAG / Vector DB
    chroma_dir: str = ".chroma"
    rag_collection: str = "knowledge"
    ollama_embed_model: str = "nomic-embed-text"

settings = Settings()
