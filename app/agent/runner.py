from __future__ import annotations

from typing import Any, Dict, List
import json
import uuid

from app.core.logging import log_event
from app.schemas.tools import AgentRequest, AgentResponse, ToolCall, ToolResult
from app.tools.registry import ToolRegistry
from app.llm.ollama_provider import OllamaProvider

MAX_TOOL_ITERS = 5


async def run_agent(
    *,
    req: AgentRequest,
    registry: ToolRegistry,
    request_id: str | None = None,
) -> AgentResponse:
    tool_results: List[ToolResult] = []

    # --- Simulator branch (still useful) ---
    if req.simulate_tools:
        calls = _simulate_tool_calls(req.messages)
        for c in calls:
            log_event(level="info", message="tool_execute", request_id=request_id, tool=c.name)
            tool_results.append(await registry.execute(c))
        final_text = _compose_simulated_answer(req.messages, tool_results)
        return AgentResponse(model=req.model, output_text=final_text, tool_results=tool_results)

    provider = OllamaProvider()
    tools = registry.list_specs()
    tool_names = [t.name for t in tools]

    model = req.model or "qwen2.5"
    temperature = req.temperature

    messages: List[Dict[str, Any]] = list(req.messages or [])

    # Strict tool policy to reduce hallucinated tool outputs
    tool_policy = (
        "You are an assistant with access to tools.\n"
        f"TOOLS AVAILABLE (by index order): {tool_names}\n\n"
        "RULES:\n"
        "1) If you need current time/date, you MUST call the tool now.\n"
        "2) If you need arithmetic, you MUST call the tool calc.\n"
        "3) NEVER fabricate tool outputs.\n"
        "4) When calling a tool, call it with valid JSON arguments.\n"
        "5) After tool results are provided, write the final answer.\n"
    )

    # Prepend policy (even if user already provided a system msg)
    messages.insert(0, {"role": "system", "content": tool_policy})

    for i in range(MAX_TOOL_ITERS):
        resp = await provider.tool_call_turn(messages=messages, tools=tools, model=model, temperature=temperature)

        msg_obj = resp.get("message") or {}
        log_event(level="info", request_id=request_id, iter=i, message=msg_obj)

        assistant_text = provider.extract_assistant_text(resp)

        # ------------- KEY FIX -------------
        # Convert Ollama tool calls into ToolCall objects, mapping by index if name is blank.
        calls = _extract_and_fix_tool_calls(msg_obj, tool_names)

        # Always append assistant message (even if empty)
        messages.append({"role": "assistant", "content": assistant_text})

        # If no tool calls, and we got text => we are done
        if not calls:
            if assistant_text and assistant_text.strip():
                return AgentResponse(model=model, output_text=assistant_text, tool_results=tool_results)

            # No tool calls and no text => fallback to plain turn once
            log_event(level="warning", message="tool_mode_empty_fallback_plain", request_id=request_id, iter=i)
            fallback = await provider.plain_turn(messages=messages, model=model, temperature=temperature)
            fallback_text = provider.extract_assistant_text(fallback).strip()
            if not fallback_text:
                return AgentResponse(
                    model=model,
                    output_text="(No output from model. Try a different model or prompt.)",
                    tool_results=tool_results,
                )
            return AgentResponse(model=model, output_text=fallback_text, tool_results=tool_results)

        # Execute each tool call
        for c in calls:
            log_event(level="info", message="tool_requested", request_id=request_id, tool=c.name, args=c.arguments)
            result = await registry.execute(c)
            tool_results.append(result)

            # Feed tool result back to the model.
            # Use JSON string for content to be safe across models.
            messages.append(
                {
                    "role": "tool",
                    "name": result.name,
                    "content": json.dumps(result.output, ensure_ascii=False),
                }
            )

        # Loop continues: model should now produce final answer using tool outputs

    return AgentResponse(
        model=model,
        output_text="Tool loop limit reached; stopping to avoid infinite tool calling.",
        tool_results=tool_results,
    )


def _extract_and_fix_tool_calls(msg_obj: Dict[str, Any], tool_names: List[str]) -> List[ToolCall]:
    """
    Ollama sometimes returns function.index but leaves function.name empty.
    We map index -> tool_names[index].
    """
    raw_calls = msg_obj.get("tool_calls") or []
    out: List[ToolCall] = []

    for c in raw_calls:
        fn = c.get("function") or {}
        idx = fn.get("index")
        name = fn.get("name")
        args = fn.get("arguments") or {}

        # Normalize args if it's a JSON string
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}

        if not isinstance(args, dict):
            args = {}

        # If name missing, try index mapping
        if not isinstance(name, str) or not name.strip():
            if isinstance(idx, int) and 0 <= idx < len(tool_names):
                name = tool_names[idx]
            else:
                # can't fix it; skip
                continue

        out.append(
            ToolCall(
                id=c.get("id") or str(uuid.uuid4()),
                name=name.strip(),
                arguments=args,
            )
        )

    return out


def _simulate_tool_calls(messages: List[Dict[str, Any]]) -> List[ToolCall]:
    calls: List[ToolCall] = []
    for m in messages:
        if m.get("role") != "user":
            continue
        text = (m.get("content") or "").lower()

        if "time" in text:
            calls.append(ToolCall(id=str(uuid.uuid4()), name="now", arguments={}))

        if "calc:" in text:
            expr = (m.get("content") or "").split("calc:", 1)[1].strip()
            calls.append(ToolCall(id=str(uuid.uuid4()), name="calc", arguments={"expression": expr}))
    return calls


def _compose_simulated_answer(messages: List[Dict[str, Any]], results: List[ToolResult]) -> str:
    user_text = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "")
    parts = [f"User asked: {user_text}"]
    for r in results:
        parts.append(f"Tool {r.name} → {r.output}")
    return "\n".join(parts)
