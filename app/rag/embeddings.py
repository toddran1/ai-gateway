from __future__ import annotations

from typing import List
import httpx

from app.core.config import settings
from app.core.errors import UpstreamUnavailable, UpstreamBadResponse, UpstreamTimeout


async def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Uses Ollama embeddings API:
      POST /api/embeddings
    """
    if not texts:
        return []

    out: List[List[float]] = []
    async with httpx.AsyncClient(timeout=60.0) as client:
        for t in texts:
            try:
                r = await client.post(
                    f"{settings.ollama_base_url}/api/embeddings",
                    json={"model": settings.ollama_embed_model, "prompt": t},
                )
                r.raise_for_status()
                data = r.json()
                emb = data.get("embedding")
                if not isinstance(emb, list):
                    raise UpstreamBadResponse("Embeddings response missing 'embedding'")
                out.append(emb)
            except httpx.TimeoutException:
                raise UpstreamTimeout("Embedding request timed out")
            except httpx.HTTPStatusError as e:
                raise UpstreamBadResponse(f"Embedding HTTP error ({e.response.status_code})")
            except httpx.NetworkError:
                raise UpstreamUnavailable("Ollama not reachable for embeddings")

    return out
