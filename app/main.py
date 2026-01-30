from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.api.rag_routes import router as rag_router
from app.core.middleware import RequestContextMiddleware
from app.core.logging import configure_logging, log_event
from app.core.errors import AppError

configure_logging()

app = FastAPI(
    title="AI Gateway",
    version="0.1.0",
    description="Streaming chat, tool-calling agent, and local RAG (Ollama + Chroma).",
)

# ✅ CORS: allow browser clients (local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "null",  # for file:// origin in some browsers
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["x-request-id", "x-response-time-ms"],
)

app.add_middleware(RequestContextMiddleware)
app.include_router(api_router)
app.include_router(rag_router)


@app.exception_handler(AppError)
async def app_error_handler(request: Request, exc: AppError):
    request_id = getattr(request.state, "request_id", None)
    log_event(
        level="error",
        message="app_error",
        request_id=request_id,
        code=exc.code,
        status_code=exc.status_code,
        retryable=exc.retryable,
        provider_status=exc.provider_status,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.code,
                "message": exc.message,
                "request_id": request_id,
                "retryable": exc.retryable,
            }
        },
    )


@app.get("/health")
def health():
    log_event(level="info", message="health_check")
    return {"status": "ok"}
