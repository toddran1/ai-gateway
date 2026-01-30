from __future__ import annotations

from typing import Any, AsyncIterator, Dict, List, Optional
import json
import httpx

from app.core.config import settings
from app.core.errors import UpstreamBadResponse, UpstreamUnavailable, UpstreamTimeout, AppError
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.tools import ToolSpec, ToolCall
from app.llm.base import LLMProvider


class OllamaProvider(LLMProvider):
    """
    Ollama native REST API:
      POST /api/chat

    Streaming is NDJSON lines:
      {"message":{"content":"..."}, "done": false}
      ...
      {"done": true}

    Tool calling:
      Send "tools": [...]
      Receive: response.message.tool_calls (model-dependent)
    """

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=settings.llm_timeout_seconds,
            connect=settings.llm_connect_timeout_seconds,
        )

    def _map_httpx_error(self, e: Exception) -> AppError:
        if isinstance(e, (httpx.TimeoutException, httpx.ReadTimeout, httpx.ConnectTimeout)):
            return UpstreamTimeout("Ollama timed out")
        if isinstance(e, httpx.NetworkError):
            return UpstreamUnavailable("Ollama network error / not running")
        if isinstance(e, httpx.HTTPStatusError):
            return UpstreamBadResponse(f"Ollama HTTP error (status {e.response.status_code})")
        return UpstreamUnavailable("Unknown Ollama error")

    async def chat(self, req: ChatRequest, request_id: Optional[str] = None) -> ChatResponse:
        payload = {
            "model": req.model or settings.ollama_model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": False,
            "options": {"temperature": req.temperature},
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout()) as client:
                r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
                r.raise_for_status()
                data = r.json()

            content = (data.get("message") or {}).get("content")
            if not isinstance(content, str):
                raise UpstreamBadResponse("Ollama returned unexpected JSON (missing message.content)")

            return ChatResponse(model=payload["model"], output_text=content)

        except Exception as e:
            raise self._map_httpx_error(e)

    async def chat_stream(self, req: ChatRequest, request_id: Optional[str] = None) -> AsyncIterator[str]:
        payload = {
            "model": req.model or settings.ollama_model,
            "messages": [m.model_dump() for m in req.messages],
            "stream": True,
            "options": {"temperature": req.temperature},
        }

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", f"{settings.ollama_base_url}/api/chat", json=payload) as r:
                    r.raise_for_status()

                    async for line in r.aiter_lines():
                        if not line:
                            continue

                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        msg = obj.get("message") or {}
                        delta = msg.get("content")
                        if isinstance(delta, str) and delta:
                            yield delta

                        if obj.get("done") is True:
                            break

        except Exception as e:
            raise self._map_httpx_error(e)

    async def tool_call_turn(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: List[ToolSpec],
        model: str,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        One non-stream tool-calling turn.
        """
        payload = {
            "model": model,
            "messages": messages,
            "tools": [t.model_dump() for t in tools],
            "stream": False,
            "options": {"temperature": temperature},
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout()) as client:
                r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
                r.raise_for_status()
                return r.json()
        except Exception as e:
            raise self._map_httpx_error(e)

    async def plain_turn(
        self,
        *,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        A normal (non-tools) turn used as fallback if tool calling yields empty output.
        """
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }

        try:
            async with httpx.AsyncClient(timeout=self._timeout()) as client:
                r = await client.post(f"{settings.ollama_base_url}/api/chat", json=payload)
                r.raise_for_status()
                return r.json()
        except Exception as e:
            raise self._map_httpx_error(e)

    @staticmethod
    def extract_assistant_text(resp_json: Dict[str, Any]) -> str:
        msg = resp_json.get("message") or {}
        content = msg.get("content")
        return content if isinstance(content, str) else ""

    @staticmethod
    def extract_tool_calls(resp_json: Dict[str, Any]) -> List[ToolCall]:
        """
        Hardened: skip malformed tool calls and normalize args.
        """
        msg = resp_json.get("message") or {}
        calls = msg.get("tool_calls") or []

        out: List[ToolCall] = []
        for c in calls:
            fn = c.get("function") or {}
            name = fn.get("name")
            args = fn.get("arguments") or {}

            if not isinstance(name, str) or not name.strip():
                continue

            # Ollama models sometimes return arguments as a JSON string
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}

            if not isinstance(args, dict):
                args = {}

            out.append(
                ToolCall(
                    id=c.get("id") or "toolcall",
                    name=name.strip(),
                    arguments=args,
                )
            )
        return out
