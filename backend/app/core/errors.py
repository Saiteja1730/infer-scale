"""Error taxonomy and handlers.

Every failure leaves the API in the same envelope so a client (and the
dashboard) can branch on `error.code` instead of parsing prose:

    {"error": {"code", "message", "details", "request_id", "timestamp"}}
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger, request_id_var


class ErrorCode:
    BAD_REQUEST = "bad_request"
    VALIDATION_ERROR = "validation_error"
    UNAUTHORIZED = "unauthorized"
    FORBIDDEN = "forbidden"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    RATE_LIMITED = "rate_limited"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_ERROR = "provider_error"
    MODEL_NOT_FOUND = "model_not_found"
    REQUEST_CANCELLED = "request_cancelled"
    SERVICE_UNAVAILABLE = "service_unavailable"
    OVERLOADED = "overloaded"
    QUEUE_TIMEOUT = "queue_timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    TIMEOUT = "timeout"
    INTERNAL_ERROR = "internal_error"


class AppError(Exception):
    """An error we raise deliberately and describe to the client."""

    status_code = 500
    code = ErrorCode.INTERNAL_ERROR

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code
        self.details = details
        self.headers = headers or {}


class BadRequestError(AppError):
    status_code = 400
    code = ErrorCode.BAD_REQUEST


class UnauthorizedError(AppError):
    status_code = 401
    code = ErrorCode.UNAUTHORIZED


class ForbiddenError(AppError):
    status_code = 403
    code = ErrorCode.FORBIDDEN


class NotFoundError(AppError):
    status_code = 404
    code = ErrorCode.NOT_FOUND


class ConflictError(AppError):
    status_code = 409
    code = ErrorCode.CONFLICT


class RateLimitedError(AppError):
    status_code = 429
    code = ErrorCode.RATE_LIMITED


class ProviderUnavailableError(AppError):
    status_code = 503
    code = ErrorCode.PROVIDER_UNAVAILABLE


class ProviderError(AppError):
    status_code = 502
    code = ErrorCode.PROVIDER_ERROR


class ModelNotFoundError(AppError):
    status_code = 404
    code = ErrorCode.MODEL_NOT_FOUND


class PayloadTooLargeError(AppError):
    status_code = 413
    code = ErrorCode.PAYLOAD_TOO_LARGE


class OverloadedError(AppError):
    """The gateway is at capacity and refused this request (backpressure)."""

    status_code = 503
    code = ErrorCode.OVERLOADED


class QueueTimeoutError(AppError):
    """The request waited longer than the queue timeout and was dropped."""

    status_code = 429
    code = ErrorCode.QUEUE_TIMEOUT


class ResourceExhaustedError(AppError):
    """The request cannot fit the configured memory or token budget."""

    status_code = 503
    code = ErrorCode.RESOURCE_EXHAUSTED


class RequestCancelledError(AppError):
    status_code = 409
    code = ErrorCode.REQUEST_CANCELLED


class ServiceUnavailableError(AppError):
    """A subsystem this endpoint needs is not running in this process."""

    status_code = 503
    code = ErrorCode.SERVICE_UNAVAILABLE


def error_body(
    code: str, message: str, details: Any = None
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
            "request_id": request_id_var.get(),
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
    }


def _status_to_code(status_code: int) -> str:
    return {
        400: ErrorCode.BAD_REQUEST,
        401: ErrorCode.UNAUTHORIZED,
        403: ErrorCode.FORBIDDEN,
        404: ErrorCode.NOT_FOUND,
        405: ErrorCode.BAD_REQUEST,
        409: ErrorCode.CONFLICT,
        413: ErrorCode.PAYLOAD_TOO_LARGE,
        422: ErrorCode.VALIDATION_ERROR,
        429: ErrorCode.RATE_LIMITED,
    }.get(status_code, ErrorCode.INTERNAL_ERROR)


def register_exception_handlers(app: FastAPI) -> None:
    log = get_logger("app.errors")

    @app.exception_handler(AppError)
    async def _app_error(request: Request, exc: AppError) -> JSONResponse:
        log.warning(
            "request_failed",
            extra={
                "error_code": exc.code,
                "status_code": exc.status_code,
                "path": request.url.path,
                "details": exc.details,
            },
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.code, exc.message, exc.details),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            {
                "field": ".".join(str(part) for part in err.get("loc", ())),
                "message": err.get("msg", "invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=error_body(
                ErrorCode.VALIDATION_ERROR, "Request validation failed", details
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = _status_to_code(exc.status_code)
        detail = exc.detail if isinstance(exc.detail, str) else None
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(code, detail or "Request failed", None),
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled_exception", extra={"path": request.url.path})
        return JSONResponse(
            status_code=500,
            content=error_body(
                ErrorCode.INTERNAL_ERROR, "Internal server error", None
            ),
        )
