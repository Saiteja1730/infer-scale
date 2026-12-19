"""Request correlation, body limits, security headers and trace lifecycle.

``RequestContextMiddleware`` attaches a correlation id to every request, starts
a trace, logs one line per request and closes the trace. The id is reused when
the client sends a sane ``X-Request-ID``, so a proxy or a load generator can
line up its own log with ours.

``BodySizeLimitMiddleware`` refuses an oversized body before the application
parses it. It checks ``Content-Length`` first and then counts the bytes actually
streamed, so a chunked upload without a length cannot slip past.

``SecurityHeadersMiddleware`` sets the headers that cost nothing and close
whole classes of browser-side mistake. The gateway serves JSON and an SSE
stream, so the policy is strict and does not need to allow scripts.
"""

from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import get_logger, request_id_var, user_id_var

REQUEST_ID_HEADER = "X-Request-ID"
_log = get_logger("app.access")


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach a correlation id to every request, trace it and log one line."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)
        # Imported lazily so tests can build an app without the tracing module.
        from app.observability.tracing import trace_store  # noqa: PLC0415

        self._traces = trace_store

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
        trace = self._traces.begin(
            request_id, method=request.method, path=request.url.path
        )
        request.state.trace_id = trace.trace_id
        started = time.perf_counter()
        status_code = 500
        response: Response | None = None
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            self._traces.finish(
                request_id,
                status="error" if status_code >= 500 else "completed",
                status_code=status_code,
                user_id=getattr(request.state, "user_id", None),
            )
            _log.info(
                "request_completed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": duration_ms,
                    "client": request.client.host if request.client else None,
                    "trace_id": trace.trace_id,
                    "auth_method": getattr(request.state, "auth_method", None),
                },
            )
            try:
                if response is not None:
                    response.headers[REQUEST_ID_HEADER] = request_id
                    response.headers["X-Process-Time-Ms"] = f"{duration_ms}"
                    response.headers["X-Trace-ID"] = trace.trace_id
            except Exception:  # pragma: no cover - headers already sent
                pass
            user_id_var.reset(user_token)
            request_id_var.reset(token)


class BodySizeLimitMiddleware:
    """Reject a request body larger than the configured limit.

    ``Content-Length`` is checked first because it costs nothing. The byte
    counter then catches a chunked body that declares no length, so the limit
    holds for every client, not only honest ones.
    """

    def __init__(self, app: ASGIApp, max_bytes: int = 1_048_576) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared:
            try:
                if int(declared) > self.max_bytes:
                    await self._reject(scope, send)
                    return
            except ValueError:
                await self._reject(scope, send)
                return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLarge:
            await self._reject(scope, send)

    async def _reject(self, scope: Scope, send: Send) -> None:
        request_id = None
        for name, value in scope.get("headers") or []:
            if name == b"x-request-id":
                request_id = value.decode("latin-1", "ignore")
        payload = {
            "error": {
                "code": "payload_too_large",
                "message": f"Request body exceeds {self.max_bytes} bytes",
                "details": {"limit_bytes": self.max_bytes},
                "request_id": request_id,
            }
        }
        response = JSONResponse(status_code=413, content=payload)
        await response(scope, _no_receive, send)


class _BodyTooLarge(Exception):
    """Internal signal: the streamed body passed the limit."""


async def _no_receive() -> Message:  # pragma: no cover - the app never reads again
    return {"type": "http.disconnect"}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Headers that close browser-side footguns. Safe for JSON and SSE."""

    HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
        # The API returns data, never HTML that should run anything.
        "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
        "Cache-Control": "no-store",
    }

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response = await call_next(request)
        for header, value in self.HEADERS.items():
            response.headers.setdefault(header, value)
        return response
