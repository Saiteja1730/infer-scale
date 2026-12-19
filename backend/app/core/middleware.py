"""Request correlation, timing and access logging."""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import get_logger, request_id_var, user_id_var

REQUEST_ID_HEADER = "X-Request-ID"
_log = get_logger("app.access")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a correlation id to every request and log one line per request.

    An inbound X-Request-ID is reused when it looks like a sane token, so a
    client or a proxy can correlate its own trace with ours.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = (
            incoming
            if incoming and len(incoming) <= 128 and incoming.isprintable()
            else f"req_{uuid.uuid4().hex[:24]}"
        )
        token = request_id_var.set(request_id)
        user_token = user_id_var.set(None)
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            _log.info(
                "request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "client": request.client.host if request.client else None,
                },
            )
            try:
                if "response" in locals() and response is not None:
                    response.headers[REQUEST_ID_HEADER] = request_id
                    response.headers["X-Process-Time-Ms"] = f"{duration_ms}"
            except Exception:  # pragma: no cover - headers already sent
                pass
            user_id_var.reset(user_token)
            request_id_var.reset(token)
