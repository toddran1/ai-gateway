import json
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.tools import AgentRequest, AgentResponse
from app.core.guardrails import validate_chat_request
from app.core.logging import log_event
from app.core.errors import AppError
from app.llm.openai_provider import OpenAIProvider

from app.tools.registry import ToolRegistry
from app.tools.builtin import register_builtin_tools
from app.agent.runner import run_agent
from app.llm.factory import get_provider

router = APIRouter(prefix="/v1", tags=["Chat & Agent"])
provider = get_provider()

# Tool registry (singleton for app lifetime)
tool_registry = ToolRegistry()
register_builtin_tools(tool_registry)

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat completion (non-streaming)",
    description="Send messages to the model and receive a single response."
)
async def chat(req: ChatRequest, request: Request):
    validate_chat_request(req)
    request_id = getattr(request.state, "request_id", None)
    log_event(level="info", message="chat_request", request_id=request_id, model=req.model, messages=len(req.messages))
    return await provider.chat(req, request_id=request_id)

@router.post(
    "/chat/stream",
    summary="Chat completion (streaming over SSE)",
    description="Streams chat tokens as Server-Sent Events."
)
async def chat_stream(req: ChatRequest, request: Request):
    validate_chat_request(req)
    request_id = getattr(request.state, "request_id", None)

    log_event(level="info", message="chat_stream_request", request_id=request_id, model=req.model, messages=len(req.messages))

    async def event_stream():
        yield "data: " + json.dumps({"type": "start", "request_id": request_id}) + "\n\n"
        try:
            async for text_delta in provider.chat_stream(req, request_id=request_id):
                yield "data: " + json.dumps({"type": "delta", "text": text_delta}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"
        except AppError as e:
            log_event(level="error", message="chat_stream_app_error", request_id=request_id, code=e.code)
            yield "data: " + json.dumps({"type": "error", "code": e.code, "message": e.message}) + "\n\n"
        except Exception as e:
            log_event(level="error", message="chat_stream_error", request_id=request_id, error=str(e))
            yield "data: " + json.dumps({"type": "error", "code": "STREAM_FAILED", "message": "stream failed"}) + "\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@router.post(
    "/agent",
    response_model=AgentResponse,
    summary="Tool-calling agent",
    description="Runs an agent loop that may invoke registered tools and returns the final answer plus tool results."
)
async def agent(req: AgentRequest, request: Request):
    request_id = getattr(request.state, "request_id", None)

    log_event(
        level="info",
        message="agent_request",
        request_id=request_id,
        model=req.model,
        simulate_tools=req.simulate_tools,
    )

    return await run_agent(req=req, registry=tool_registry, request_id=request_id)
