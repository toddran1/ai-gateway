from typing import AsyncIterator
import json
import httpx

from app.core.config import settings
from app.core.logging import log_event
from app.core.retry import retry_async
from app.core.errors import (
    UpstreamTimeout,
    UpstreamRateLimited,
    UpstreamUnavailable,
    UpstreamBadResponse,
    AppError,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.llm.base import LLMProvider


class OpenAIProvider(LLMProvider):
    def _headers(self, request_id: str | None):
        headers = {"Content-Type": "application/json"}
        if settings.openai_api_key:
            headers["Authorization"] = f"Bearer {settings.openai_api_key}"
        if request_id:
            headers["X-Request-Id"] = request_id
        return headers

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            timeout=settings.llm_timeout_seconds,
            connect=settings.llm_connect_timeout_seconds,
        )

    def _map_httpx_error(self, e: Exception) -> AppError:
        # Timeouts / connect issues
        if isinstance(e, (httpx.TimeoutException, httpx.ReadTimeout, httpx.ConnectTimeout)):
            return UpstreamTimeout()

        # Network errors / DNS / connection drops
        if isinstance(e, httpx.NetworkError):
            return UpstreamUnavailable("LLM provider network error")

        # HTTP status errors
        if isinstance(e, httpx.HTTPStatusError):
            status = e.response.status_code
            if status == 429:
                err = UpstreamRateLimited()
                err.provider_status = status
                return err
            if 500 <= status <= 599:
                err = UpstreamUnavailable()
                err.provider_status = status
                return err

            # Non-retryable 4xx usually indicates request issues (or auth)
            err = UpstreamBadResponse(f"LLM provider error (status {status})")
            err.provider_status = status
            return err

        # Unknown
        return UpstreamUnavailable("Unknown upstream error")

    def _is_retryable(self, e: Exception) -> bool:
        mapped = self._map_httpx_error(e)
        return mapped.retryable

    async def chat(self, req: ChatRequest, request_id: str | None = None) -> ChatResponse:
        if not settings.openai_api_key:
            return ChatResponse(model=req.model, output_text="(stub) Set OPENAI_API_KEY to call the real model.")

        payload = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
        }

        async def attempt() -> ChatResponse:
            async with httpx.AsyncClient(timeout=self._timeout()) as client:
                r = await client.post(
                    f"{settings.openai_base_url}/chat/completions",
                    headers=self._headers(request_id),
                    json=payload,
                )
                r.raise_for_status()
                data = r.json()

            try:
                text = data["choices"][0]["message"]["content"]
            except Exception:
                raise UpstreamBadResponse("LLM provider returned unexpected JSON")

            return ChatResponse(model=req.model, output_text=text)

        try:
            return await retry_async(
                attempt,
                retries=settings.llm_retries,
                base=settings.llm_retry_backoff_base,
                max_delay=settings.llm_retry_backoff_max,
                is_retryable=self._is_retryable,
            )
        except Exception as e:
            mapped = self._map_httpx_error(e)
            log_event(
                level="error",
                message="llm_chat_failed",
                request_id=request_id,
                code=mapped.code,
                provider_status=mapped.provider_status,
                retryable=mapped.retryable,
            )
            raise mapped

    async def chat_stream(self, req: ChatRequest, request_id: str | None = None) -> AsyncIterator[str]:
        """
        Streaming: we do NOT retry mid-stream (too easy to duplicate tokens).
        If it fails, the route emits a final SSE error event.
        """
        if not settings.openai_api_key:
            yield "(stub) streaming not enabled without OPENAI_API_KEY"
            return

        payload = {
            "model": req.model,
            "messages": [m.model_dump() for m in req.messages],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    "POST",
                    f"{settings.openai_base_url}/chat/completions",
                    headers=self._headers(request_id),
                    json=payload,
                ) as r:
                    r.raise_for_status()

                    async for line in r.aiter_lines():
                        if not line or not line.startswith("data: "):
                            continue

                        data_str = line[len("data: "):].strip()
                        if data_str == "[DONE]":
                            break

                        try:
                            payload = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        choices = payload.get("choices") or []
                        if not choices:
                            continue

                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text:
                            yield text
        except Exception as e:
            raise self._map_httpx_error(e)
