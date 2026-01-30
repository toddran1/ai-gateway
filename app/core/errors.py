from dataclasses import dataclass
from typing import Optional

@dataclass
class AppError(Exception):
    code: str
    message: str
    status_code: int = 500
    retryable: bool = False
    provider_status: Optional[int] = None

class UpstreamTimeout(AppError):
    def __init__(self, message="LLM provider timed out"):
        super().__init__(code="UPSTREAM_TIMEOUT", message=message, status_code=504, retryable=True)

class UpstreamRateLimited(AppError):
    def __init__(self, message="LLM provider rate limited"):
        super().__init__(code="UPSTREAM_RATE_LIMITED", message=message, status_code=429, retryable=True)

class UpstreamUnavailable(AppError):
    def __init__(self, message="LLM provider unavailable"):
        super().__init__(code="UPSTREAM_UNAVAILABLE", message=message, status_code=503, retryable=True)

class UpstreamBadResponse(AppError):
    def __init__(self, message="LLM provider returned an invalid response"):
        super().__init__(code="UPSTREAM_BAD_RESPONSE", message=message, status_code=502, retryable=False)
