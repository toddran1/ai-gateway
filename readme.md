# AI Gateway (Local) — Streaming Chat, Tools Agent, and RAG

A FastAPI-based AI gateway that supports:
- Streaming chat over SSE
- Tool-calling agent (now/calc)
- Local RAG with citations (Chroma + Ollama embeddings)
- Streaming RAG answers + citations

## Requirements
- Python 3.11+
- Ollama installed and running
- (Optional) Node/Static server for the UI

## Setup

### 1) Create venv + install deps (Terminal):
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install chromadb

2) Start Ollama
ollama serve
ollama pull qwen2.5
ollama pull nomic-embed-text

3) Configure environment

Create .env:

LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1
OLLAMA_EMBED_MODEL=nomic-embed-text
CHROMA_DIR=.chroma
RAG_COLLECTION=knowledge

4) Run API
uvicorn app.main:app --reload


Open:

Swagger: http://127.0.0.1:8000/docs

Endpoints
Chat

POST /v1/chat

POST /v1/chat/stream (SSE)

Agent

POST /v1/agent

RAG

POST /v1/rag/ingest (supports replace_existing)

POST /v1/rag/query

POST /v1/rag/query/stream (SSE)

POST /v1/rag/delete

POST /v1/rag/reset

UI

Serve the client:

python -m http.server 5173 --directory client


Open:

http://127.0.0.1:5173/stream.html


### Other endpoints ###

Swagger UI: http://127.0.0.1:8000/docs

ReDoc: http://127.0.0.1:8000/redoc

OpenAPI JSON: http://127.0.0.1:8000/openapi.json