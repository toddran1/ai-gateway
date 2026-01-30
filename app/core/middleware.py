import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Use incoming request id if provided, otherwise generate one
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        start = time.time()

        # Stash on request.state so handlers can access it
        request.state.request_id = request_id

        try:
            response: Response = await call_next(request)
        finally:
            duration_ms = (time.time() - start) * 1000
            # Minimal server-side log (we’ll improve in the logger step below)
            print(f"[request] id={request_id} {request.method} {request.url.path} duration_ms={duration_ms:.2f}")

        # Add to response so clients can correlate
        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = f"{duration_ms:.2f}"
        return response
